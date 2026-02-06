import operator
from typing import Annotated, List, Dict, Any, TypedDict, Union
from langchain_core.messages import AnyMessage

def merge_dicts(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """
    辅助函数：用于合并字典类型的状态。
    例如：如果 A 节点更新了 file_env 的一部分，B 节点更新了另一部分，
    这个函数确保两者都被保留，而不是直接覆盖。
    """
    return {**a, **b}

class AgentState(TypedDict):
    """
    全能 State 定义
    对应 PDF 规划中的 '阶段一: 1.2 状态层'
    """
    
    # 1. 对话历史 (Messages)
    # Annotated[..., operator.add] 意味着新消息是"追加"进去的，而不是覆盖。
    # 这保证了多轮对话的历史完整性。
    messages: Annotated[List[AnyMessage], operator.add]
    
    # 2. File System 映射 (书包)
    # 让 Agent 知道语义名称与物理路径的对应关系
    # 例如: {"Table 1": "workspace/papers/001/tables/table_1.csv"}
    file_env: Annotated[Dict[str, str], merge_dicts]
    
    # 3. 思维链 / 证据链 (Scratchpad)
    #这是"Lead Scientist"做出判断的核心依据。
    # Workers (Table/Visual/Text Analysts) 会将它们的发现追加(operator.add)到这里。
    scratchpad: Annotated[List[str], operator.add]
    
    # 4. 视觉锚定数据 (Visual Attributes)
    # 存储从 Figure 中提取的元数据，例如 {"fig_1_trend": "upward", "fig_1_color": "red"}
    visual_attributes: Annotated[Dict[str, Any], merge_dicts]
    
    # 5. 代码执行结果 (Code Output)
    # 暂存 Pandas 运行后的直接输出，主要用于 Debug 或 Critic 检查
    code_output: str
    
    # 6. 路由信号 (Next Step)
    # Supervisor 决定下一步去哪 (Table_Analyst, Visual_Analyst, Lead_Scientist, FINISH)
    next_step: str