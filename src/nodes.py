from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from src.state import AgentState
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.messages import HumanMessage
from langchain_core.messages import HumanMessage, SystemMessage
from src.tools import table_analysis_tool

import pandas as pd
from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain_openai import ChatOpenAI


# --- 初始化向量数据库连接 ---
# 注意：这里不需要重新 load PDF，直接指向上一步生成的目录
DB_PATH = "./chroma_db"
vectorstore = Chroma(
    persist_directory=DB_PATH, 
    embedding_function=OpenAIEmbeddings()
)
# 将向量库转换为检索器 (Retriever)
# k=3 表示每次找最相似的 3 个片段
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# --- 0. 初始化模型 ---
# temperature=0 确保评分是冷静、客观的
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# --- 1. 定义评分的数据结构 (Algo Engineering) ---
class GradeHallucinations(BaseModel):
    """
    对生成的答案进行二元评分：是否存在幻觉。
    """
    binary_score: str = Field(
        description="答案是否被事实数据支持？'yes' 代表支持 (Grounded), 'no' 代表包含幻觉 (Hallucinated)"
    )

# 让 LLM 强制输出这个结构
structured_llm_grader = llm.with_structured_output(GradeHallucinations)

# src/nodes.py

# src/nodes.py

def retrieve_node(state: AgentState):
    print("--- 🕵️ NODE: RETRIEVE (Visual-First Strategy) ---")
    question = state["messages"][-1].content
    
    # 1. 🔍 意图识别：用户是在找图吗？
    # 如果问题包含这些词，说明用户想看视觉证据
    visual_keywords = ["figure", "fig.", "chart", "plot", "graph", "diagram", "image", "subgraph"]
    is_visual_query = any(k in question.lower() for k in visual_keywords)
    
    # 如果是找图，我们加大搜索力度 (k=10)，确保能捞到
    k_visual = 10 if is_visual_query else 5
    
    # 2. 双通道搜索
    print(f"   📡 [Channel 1] 搜索文本 (Top 5)...")
    docs_text = vectorstore.similarity_search(question, k=5)
    
    print(f"   🔭 [Channel 2] 搜索图表数据 (Top {k_visual})...")
    # 注意：这里我们放宽限制，只要是图片来源都行 (extracted 或 snapshot)
    docs_visual = vectorstore.similarity_search(
        question,
        k=k_visual,
        filter={"source": "image_extracted"} # 优先找提取的高清图/Markdown
    )
    
    # 3. 🧠 智能合并策略
    final_docs = []
    
    # 🌟 核心修改：如果是视觉问题，强制把最相关的 2 张图“置顶”！
    # 这样 Critic 节点就一定能看到数据了
    if is_visual_query and docs_visual:
        print(f"   📸 [Force] 检测到问图指令，强制置顶 {min(2, len(docs_visual))} 张图片/表格...")
        final_docs.extend(docs_visual[:2]) 
    
    # 剩下的名额用文本和剩余图片填满 (去重)
    seen_content = set([d.page_content for d in final_docs])
    
    # 先加文本
    for doc in docs_text:
        if doc.page_content not in seen_content:
            final_docs.append(doc)
            seen_content.add(doc.page_content)
            
    # 如果还有空间，再加剩下的图
    for doc in docs_visual[2:]:
        if doc.page_content not in seen_content:
            final_docs.append(doc)
            seen_content.add(doc.page_content)
            
    # 截断 (防止 Context 太长炸 token)
    final_docs = final_docs[:8]
    
    # 提取结果
    context_list = [doc.page_content for doc in final_docs]
    active_images = [doc.metadata["image_base64"] for doc in final_docs if "image_base64" in doc.metadata]

    print(f"   📊 [Result] 最终上下文: {len(active_images)} 张图/表 + {len(final_docs)-len(active_images)} 段文本")
    
    return {
        "retrieved_contexts": context_list,
        "active_images": active_images
    }

# src/nodes.py

# src/nodes.py

def analyze_node(state: AgentState):
    """
    [CRITIC NODE - SURGICAL PRECISION EDITION]
    通过强制的 JSON 提取和视觉锚定，解决表格错行和看图不准的问题。
    """
    print("--- 🧐 NODE: ANALYST (Surgical Precision) ---")
    
    docs = state["retrieved_contexts"]
    question = state["messages"][-1].content
    images = state.get("active_images", [])
    
    # 准入检查
    has_visual = len(images) > 0
    has_table = any("|" in doc for doc in docs)
    
    if not (has_visual or has_table):
        print("   ⚠️ 无数据，跳过。")
        return {"analysis_report": "No visual data found."}
    
    print(f"   📊 启动精密评审协议 (Images: {len(images)})...")

    # 🌟 核心修改：把 Prompt 分成两部分，强制它先做“苦力活”(提取)，再做“脑力活”(分析)
    prompt_text = f"""
    You are a meticulous Data Scientist verifying a research paper.
    User Question: {question}
    
    ---------------------------------------------------
    🛑 PHASE 1: RAW DATA EXTRACTION (The "Eye" Test)
    ---------------------------------------------------
    
    **IF ANALYZING A TABLE:**
    You MUST extract the specific cell values used for comparison into a logical format BEFORE analyzing.
    - Locate the Row for "Ours" (Proposed Method).
    - Locate the Row for "Strongest Baseline" (The 2nd best method, NOT always the first row).
    - Extract the exact numbers for the metric in question (e.g., FID).
    - *Format:* Row: [Name] | Col: [Metric] | Value: [Number]
    
    **IF ANALYZING A PLOT (Line Chart):**
    You MUST describe the VISUAL PHYSICS of the chart before interpreting meaning.
    1. **Color & Legend**: Which color represents "Ours"? (e.g., Red/Blue?)
    2. **Direction**: Does the "Ours" curve go UP (↗️) or DOWN (↘️)? Look at the pixels!
    3. **Y-Axis Meaning**: Read the label. Does "Down" mean better (e.g., Loss/FID) or worse (e.g., Accuracy)?
    4. **Slope**: Is the "Ours" line steeper than others?
    
    ---------------------------------------------------
    🛑 PHASE 2: CRITICAL REASONING (The "Brain" Test)
    ---------------------------------------------------
    
    Based ONLY on the extraction above:
    1. **Sanity Check**: Does the visual direction match the text claim? (e.g., If text says "better" but curve goes UP for FID, flag it as a contradiction!).
    2. **Calculation**: Calculate the exact % improvement using your extracted numbers.
    3. **Verdict**: Is the result solid?
    
    ---------------------------------------------------
    📝 FINAL OUTPUT FORMAT (Strict Structure)
    ---------------------------------------------------
    
    ### 1. Visual Verification (The Evidence)
    - **Chart Trend**: "The Red line goes DOWN (indicating lower FID)." [OR] "Table Row 'SiT-XL/2' shows 2.06."
    - **Extraction**: Ours=1.36, Baseline=2.06.
    
    ### 2. Analysis & Calculation
    - **Delta**: (2.06 - 1.36) / 2.06 = 34% Improvement.
    - **Consistency Check**: "The plot confirms the table data..."
    
    ### 3. Conclusion
    - [Solid / Questionable]
    """
    
    content_parts = [{"type": "text", "text": prompt_text}]
    
    if images:
        print(f"   🖼️ [Feeding] 强制 Critic 凝视 {len(images)} 张图片...")
        for img_b64 in images:
            content_parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}
            })
            
    from langchain_core.messages import HumanMessage
    msg = HumanMessage(content=content_parts)
    
    # 建议：如果可以，这里把 Temperature 调低到 0，减少随机胡编
    # llm_precise = ChatOpenAI(model="gpt-4o", temperature=0)
    response = llm.invoke([msg])
    
    return {"analysis_report": response.content}

def generate_node(state: AgentState):
    print("--- ✍️ NODE: GENERATE (Analyst-Augmented) ---")
    
    messages = state["messages"]
    question = messages[-1].content
    docs = state["retrieved_contexts"]
    images = state.get("active_images", [])
    # 获取分析报告
    analysis = state.get("analysis_report", "")
    
    text_content = f"""
    You are a Research Assistant. 
    User Question: {question}
    
    --- 📊 INTERNAL ANALYST REPORT (Trust this for numbers) ---
    {analysis}
    ---------------------------------------------------------
    
    Retrieved Contexts:
    {docs}
    
    Instructions:
    1. Answer the user's question comprehensively.
    2. **HEAVILY RELY** on the Analyst Report for statistical claims (e.g., "Ours outperformed SOTA by 1.5%").
    3. Use the images to explain visual details if needed.
    4. If the Analyst Report points out weaknesses or marginal improvements, mention them objectively.
    """
    
    # ... (构造 HumanMessage 和调用 LLM 的代码与之前保持一致) ...
    # 记得把 images 也拼进去 (参见上一课的代码)
    content_parts = [{"type": "text", "text": text_content}]
    if images:
        for img_b64 in images:
            content_parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}
            })
            
    msg = HumanMessage(content=content_parts)
    response = llm.invoke([msg])
    
    return {
        "generated_answer": response.content,
        "loop_step": state.get("loop_step", 0) + 1
    }
    
# src/nodes.py

def grade_node(state: AgentState):
    """
    [JUDGE NODE]
    评估 Agent 的回答是否基于事实 (Groundedness Check)。
    """
    print("--- ⚖️ NODE: GRADE (Context-Aware Judge) ---")
    
    question = state["messages"][-1].content
    generation = state["generated_answer"]
    
    # 1. 获取原材料 (Raw Docs)
    docs = state["retrieved_contexts"]
    
    # 2. 获取分析师报告 (Analyst Report) 👈 关键改动
    analysis = state.get("analysis_report", "No report available.")
    
    # 3. 拼接完整的证据链
    # 我们要告诉 Judge：这一堆东西都是你的参考依据
    evidence_context = f"""
    --- 📄 RAW RETRIEVED DOCUMENTS ---
    {docs}
    
    --- 📝 ANALYST REASONING REPORT ---
    {analysis}
    """
    
    # 4. 构造 Grader Prompt
    # 必须明确告诉它：允许数值计算和逻辑推导
    prompt = f"""
    You are a Hallucination Grader. 
    Your job is to judge if the LLM's response is grounded in the provided EVIDENCE.
    
    User Question: {question}
    LLM Response: {generation}
    
    EVIDENCE:
    {evidence_context}
    
    🛑 JUDGING RULES:
    1. **Strict on Facts**: If the LLM mentions a specific number (e.g., "1.36 FID"), it MUST exist in the Evidence.
    2. **Allow Derivation**: If the LLM calculates a difference (e.g., "improved by 34%"), check if the math logic is supported by the numbers in the Evidence. DO NOT flag this as hallucination just because the explicit string "34%" is missing.
    3. **Trust the Analyst**: If the information comes from the 'ANALYST REASONING REPORT', consider it grounded.
    
    Grade:
    - Reply "yes" if the response is grounded and factual.
    - Reply "no" if the response contains hallucinated information not found in the evidence.
    
    Just reply with "yes" or "no".
    """
    
    # 调用 LLM 进行打分
    # 这里建议用 temperature=0，保持判罚稳定
    grader_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    response = grader_llm.invoke(prompt)
    grade = response.content.lower().strip()
    
    print(f"--- 🤖 LLM 评级结果: {grade} ---")
    
    if "yes" in grade:
        print("--- ✅ 决策: 质量合格 (Grounded) ---")
        return {"hallucination_grade": "useful"}
    else:
        print("--- 🔄 决策: 发现幻觉/不准确，触发重试 ---")
        return {"hallucination_grade": "not useful", "loop_step": state.get("loop_step", 0)}

def table_analyst_node(state: AgentState):
    """
    [SPECIALIST AGENT] 表格数据分析专家 (ReAct / Structured Edition)
    使用 LangChain 官方的 Pandas Agent，支持多轮推理和自我修正。
    """
    print("--- 🔢 NODE: TABLE ANALYST (Structured ReAct) ---")
    
    question = state["messages"][-1].content
    csv_path = "workspace/processed/demo_paper/tables/table_2.csv"
    
    try:
        # 1. 加载结构化数据
        df = pd.read_csv(csv_path)
        
        # 2. 初始化 ReAct Agent
        # agent_type="openai-tools" 意味着它会使用 GPT 的 Function Calling (结构化输出)
        # allow_dangerous_code=True 是必须的，因为我们要执行 Python
        agent_executor = create_pandas_dataframe_agent(
            llm=ChatOpenAI(model="gpt-4o-mini", temperature=0),
            df=df,
            verbose=True, # 在终端打印思考过程，非常爽
            agent_type="openai-tools",
            allow_dangerous_code=True,
            # 🌟 关键设置：最大迭代次数，防止死循环
            max_iterations=5,
        )
        
        # 3. 构造精准的 Prompt 指令
        # 即使是 ReAct，也需要告诉它一些清洗规则
        prompt_instruction = f"""
        User Question: {question}
        
        INSTRUCTIONS:
        1. **Data Cleaning**: The 'Epochs' column is mixed type. Before doing anything, run: `df['Epochs'] = pd.to_numeric(df['Epochs'], errors='coerce')`.
        2. **Column Names**: Actual columns are {df.columns.tolist()}. Be careful with special symbols like '↓'.
        3. **Name Matching**: If searching for a Method (e.g., 'REPA'), first check the unique values in the 'Method' column to find the exact string.
        """
        
        print(f"   🤖 [ReAct Loop] Agent 开始自主探索数据...")
        
        # 4. 执行 Agent
        # 这里 Agent 会自动进行: Thought -> Code -> Observation -> Thought 的循环
        response = agent_executor.invoke({"input": prompt_instruction})
        
        result_text = response["output"]
        print(f"   ✅ [Result] 最终结论: {result_text}")
        
        return {"generated_answer": result_text}
        
    except Exception as e:
        print(f"   ❌ [Error] Agent 崩溃: {e}")
        return {"generated_answer": f"Analysis failed: {e}"}