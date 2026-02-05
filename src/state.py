# #region agent log
import json, time
open("/Users/panruili/ArXiv-MM/.cursor/debug.log", "a").write(json.dumps({"location": "state.py:entry", "message": "state module loading", "data": {"__file__": __file__}, "sessionId": "debug-session", "runId": "run1", "hypothesisId": "H1", "timestamp": round(time.time() * 1000)}, ensure_ascii=False) + "\n")
# #endregion
import operator
from typing import Annotated, List, TypedDict, Optional

# LangGraph 自带的消息合并策略，这很重要
from langgraph.graph.message import add_messages
from langchain_core.messages import AnyMessage

class AgentState(TypedDict):
    """
    ArXiv-MM 的核心状态定义。
    这里的数据结构决定了 Agent 的短期记忆和思考能力。
    """
    
    # 1. 基础对话历史
    # Annotated[list, add_messages] 的意思是：
    # 当有新消息进来时，不是覆盖，而是 append (追加) 到列表里。
    messages: Annotated[list[AnyMessage], add_messages]
    
    # 2. 上下文记忆 (RAG 的核心)
    # 我们把检索到的文本和图片描述分开存，体现"多模态"
    # 这里先用简单的 list，后面可以用更复杂的 Object
    retrieved_contexts: List[str] 
    
    # 3. 思考链 (Chain of Thought)
    # 记录 Agent 当前生成的答案，用于被 Verifier 审查
    generated_answer: Optional[str]

    # 👇 新增：用来存当前检索到的图片 Base64
    active_images: List[str]

    # 4. 纠错与反思 (Self-Correction)
    # 记录反思结果，如果 hallucination=True，就重试
    hallucination_grade: Optional[str] # "grounded" or "hallucinated"

    analysis_report: str
    
    # 5. 安全阀
    # 记录循环次数，防止 Agent 陷入死循环烧干你的 Token
    loop_step: int

# #region agent log
open("/Users/panruili/ArXiv-MM/.cursor/debug.log", "a").write(json.dumps({"location": "state.py:after_AgentState", "message": "AgentState defined", "data": {}, "sessionId": "debug-session", "runId": "run1", "hypothesisId": "H2", "timestamp": round(time.time() * 1000)}, ensure_ascii=False) + "\n")
# #endregion