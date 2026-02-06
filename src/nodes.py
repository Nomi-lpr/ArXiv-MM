import os
import json
from typing import Literal, List
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.prebuilt import create_react_agent

# 引入我们定义的状态和工具
from src.state import AgentState
from src.tools import (
    execute_pandas_code,
    read_csv_head,
    retrieve_paper_content,
    encode_image_to_base64,
)

# ==========================================
# 0. 模型配置 (Model Setup)
# ==========================================

# 通用推理模型 (Supervisor, Text Analyst, Table Analyst, Lead Scientist)
# 建议使用逻辑能力强的模型，如 GPT-4o 或 Qwen-Max
llm = ChatOpenAI(
    model="gpt-4o-mini", 
    temperature=0
)

# 视觉模型 (Visual Analyst)
# 必须支持视觉输入，如 GPT-4o, Qwen2-VL
vision_llm = ChatOpenAI(
    model="gpt-4o-mini", 
    temperature=0.1
)

# ==========================================
# 1. Supervisor Node (大脑: 路由与分发)
# ==========================================

supervisor_system_prompt = (
    "你是一个科研图表分析系统的 Supervisor (主管)。\n"
    "你的任务是根据用户的科研问题，调度最合适的专家节点去收集证据，最后交给 Lead_Scientist 进行汇总。\n"
    "\n"
    "【可用专家节点】\n"
    "1. Text_Analyst (文献专家): 擅长回答关于论文概念、背景、方法论、贡献、摘要等**纯文字/概念性**问题。使用 RAG 检索。\n"
    "2. Table_Analyst (数据专家): 擅长处理表格数据。当需要查询具体数值、计算平均值/增长率、筛选数据时调用。只看 CSV。\n"
    "3. Visual_Analyst (视觉专家): 擅长处理图表 (Figure)。当涉及趋势分析、图例颜色辨析、或需要结合视觉与数据时调用。\n"
    "4. Lead_Scientist (首席科学家/主笔): **只有当**你认为前面各位专家已经收集到了足够的数据和证据，可以回答用户问题时，才调用此节点进行最终的分析和写作。\n"
    "\n"
    "【当前环境信息】\n"
    "文件索引 (File Env): {file_env}\n"
    "已收集的证据 (Scratchpad): {scratchpad}\n"
    "\n"
    "【决策逻辑】\n"
    "- 涉及概念/定义/文字细节 -> Text_Analyst\n"
    "- 涉及表格数字计算 -> Table_Analyst\n"
    "- 涉及图表趋势/视觉 -> Visual_Analyst\n"
    "- 证据已充足/可以回答 -> Lead_Scientist\n"
    "\n"
    "请只输出下一步要调用的节点名称 (Text_Analyst / Table_Analyst / Visual_Analyst / Lead_Scientist)。"
)

def supervisor_node(state: AgentState):
    # 准备上下文数据
    file_env_str = json.dumps(state.get("file_env", {}), indent=2)
    scratchpad = "\n".join(state.get("scratchpad", []))
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", supervisor_system_prompt),
        MessagesPlaceholder(variable_name="messages"),
    ])
    
    chain = prompt | llm
    
    response = chain.invoke({
        "file_env": file_env_str, 
        "scratchpad": scratchpad,
        "messages": state["messages"]
    })
    
    decision = response.content.strip()
    
    # 简单的关键词路由逻辑
    if "Text" in decision:
        next_step = "Text_Analyst"
    elif "Table" in decision:
        next_step = "Table_Analyst"
    elif "Visual" in decision:
        next_step = "Visual_Analyst"
    else:
        next_step = "Lead_Scientist"
    
    # 将 Supervisor 的「决定」写入 scratchpad，便于调试时看到每步的 plan
    return {
        "next_step": next_step,
        "scratchpad": [f"[Supervisor] 决定: {response.content}"],
    }

# ==========================================
# 2. Text Analyst Node (文献专家: RAG)
# ==========================================

text_agent_executor = create_react_agent(
    llm,
    tools=[retrieve_paper_content],
    prompt=(
        "你是一个文献阅读专家 (Text Analyst)。\n"
        "你的任务是使用 `retrieve_paper_content` 工具从向量库中查找与用户问题相关的信息。\n"
        "请提取关键信息（定义、方法描述、结论等），并客观总结检索到的内容。\n"
        "不要试图自己编造答案，必须基于检索结果。"
    ),
)

def text_node(state: AgentState):
    result = text_agent_executor.invoke(state)
    last_message = result["messages"][-1]
    
    return {
        "messages": [last_message],
        # 将检索到的证据写入 Scratchpad，供 Lead Scientist 参考
        "scratchpad": [f"[Text Analyst] 检索发现: {last_message.content}"]
    }

# ==========================================
# 3. Table Analyst Node (数据专家: Pandas)
# ==========================================

table_agent_executor = create_react_agent(
    llm,
    tools=[execute_pandas_code, read_csv_head],
    prompt=(
        "你是一个严谨的数据科学家 (Table Analyst)。\n"
        "你的任务是编写 Pandas 代码来回答关于表格的具体问题。\n"
        "步骤：\n"
        "1. 先用 `read_csv_head` 查看 CSV 文件结构。\n"
        "2. 编写代码 `execute_pandas_code` 进行计算。\n"
        "3. 用自然语言总结计算结果。\n"
        "注意：文件路径通常在用户的 Prompt 或 file_env 中。"
    ),
)

def table_node(state: AgentState):
    # 把 file_env 注入为一条系统消息，让 Table Analyst 的 LLM 能看到可用文件路径
    file_env = state.get("file_env", {})
    file_env_str = json.dumps(file_env, indent=2, ensure_ascii=False)
    file_msg = SystemMessage(content="【当前可用文件路径】\n" + file_env_str)
    augmented_state = {**state, "messages": [file_msg] + list(state["messages"])}
    result = table_agent_executor.invoke(augmented_state)
    last_message = result["messages"][-1]

    return {
        "messages": [last_message],
        "code_output": last_message.content,
        "scratchpad": [f"[Table Analyst] 数据计算结果: {last_message.content}"]
    }

# ==========================================
# 4. Visual Analyst Node (视觉专家: Multimodal)
# ==========================================

def visual_node(state: AgentState):
    """
    视觉专家：同时具备看图能力 (Vision) 和 看数据能力 (CSV)
    """
    messages = state["messages"]
    file_env = state["file_env"]
    user_query = messages[-1].content
    
    # 1. 自动寻找相关的图表文件 (png & csv)
    target_img_path = None
    target_csv_path = None
    
    # 简单的启发式查找：遍历 file_env 找匹配的 fig
    # 实际场景中，Supervisor 最好能明确告知 "请分析 fig_1"
    # 这里我们做一个简单的关键词匹配
    for key, path in file_env.items():
        # 如果 key (e.g., "Figure 1") 出现在用户问题里，或者 path 出现在问题里
        if key.lower() in user_query.lower() or path in user_query:
            if path.endswith(".png"):
                target_img_path = path
                # 尝试找伴生的 csv
                possible_csv = path.replace(".png", ".csv")
                # 如果是多子图拆解的 CSV (e.g. fig_1_sub_a.csv)，可能需要更复杂的逻辑
                # 这里假设是最简单的情况，或者让 LLM 自己去 file_env 里找 CSV
                if os.path.exists(possible_csv):
                    target_csv_path = possible_csv
            break
            
    # 如果没找到特定文件，使用 file_env 的第一个 Figure 作为默认 (兜底)
    if not target_img_path:
         for k, v in file_env.items():
             if "fig" in k.lower() and v.endswith(".png"):
                 target_img_path = v
                 break

    if not target_img_path:
        return {
            "messages": [AIMessage(content="未找到相关的图表文件，无法进行视觉分析。")],
            "scratchpad": ["[Visual Analyst] 错误: 未找到图片文件。"]
        }

    # 2. 将本地图像编码为 Base64，供多模态模型读取
    b64_img = encode_image_to_base64(target_img_path)
    if not b64_img:
        return {
            "messages": [AIMessage(content=f"无法读取或编码图片文件: {target_img_path}")],
            "scratchpad": [f"[Visual Analyst] 错误: 无法编码图片 {target_img_path}"]
        }

    # 3. 构建多模态 Prompt（文本 + 图像）
    prompt_content = [
        {
            "type": "text", 
            "text": (
                f"你是一个视觉数据分析师。请结合图表图片和对应的数据文件来回答问题。\n"
                f"图片路径: {target_img_path}\n"
                f"数据路径: {target_csv_path if target_csv_path else '未找到CSV数据'}\n"
                "\n"
                "分析原则：\n"
                "1. **Visual Anchoring (视觉锚定)**: 用图片来确认颜色、图例映射、整体形态 (如 '红色虚线是Ours')。\n"
                "2. **Data Grounding (数据落地)**: 严禁目测数值！必须依据 CSV 数据（如果存在）或图片上的精确标注。\n"
                "   - 如果有 CSV,请在回复中明确引用数据文件中的数值。\n"
                "   - 如果没有 CSV,请尝试读取图片上的坐标轴数值，并声明这是估算值。\n"
                "\n"
                f"用户问题: {user_query}"
            )
        },
        {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/png;base64,{b64_img}"
            },
        },
    ]
    

    
    response = vision_llm.invoke([HumanMessage(content=prompt_content)])
    
    return {
        "messages": [response],
        "scratchpad": [f"[Visual Analyst] 视觉分析结论: {response.content}"]
    }

# ==========================================
# 5. Lead Scientist Node (首席科学家: 总结与执笔)
# ==========================================

scientist_system_prompt = (
    "你是一位资深的科研审稿人 (Senior Reviewer) 和领域专家。\n"
    "你的任务是根据前面专家 (Text/Table/Visual Analysts) 收集到的证据，回答用户的科研问题。\n"
    "\n"
    "【写作要求】\n"
    "1. **Evidence-Based (基于证据)**: 每一条结论都必须引用 Scratchpad 中的具体发现 (例如 '如 Table Analyst 计算所得，FID 降低了 15%...')。\n"
    "2. **Critical Thinking (批判性思维)**: 不要只做复读机。综合分析这些证据：\n"
    "   - 结果是否显著？数据是否支持作者的宣称？\n"
    "   - 文献检索的概念 (Text) 和实验数据 (Table/Visual) 是否一致？\n"
    "3. **Professional Tone**: 使用学术界的专业术语，逻辑严密，并在最后给出明确的结论。\n"
    "\n"
    "如果证据不足或有矛盾，请直接在回答中指出。\n"
    "请直接输出最终的分析报告。"
)

def lead_scientist_node(state: AgentState):
    messages = state["messages"]
    # 获取所有专家留下的“调查笔记”
    evidence_chain = "\n".join(state.get("scratchpad", []))
    
    # 获取用户最开始的问题
    # 假设 messages[0] 是用户问题，或者遍历找到最后一个 HumanMessage
    user_query = "Unknown Query"
    for m in messages:
        if isinstance(m, HumanMessage):
            user_query = m.content
            # 不 break，取最新的一个问题

    prompt = ChatPromptTemplate.from_messages([
        ("system", scientist_system_prompt),
        ("human", "用户原始问题: {user_query}\n\n=== 专家收集的证据链 ===\n{evidence}"),
    ])
    
    chain = prompt | llm
    
    response = chain.invoke({
        "user_query": user_query,
        "evidence": evidence_chain
    })
    
    return {
        "messages": [response],
        "next_step": "FINISH" # 标记流程结束
    }