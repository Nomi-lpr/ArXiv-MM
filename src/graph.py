from langgraph.checkpoint.memory import MemorySaver # 引入内存检查点
from langgraph.graph import StateGraph, END
from src.state import AgentState
from src.nodes import retrieve_node, generate_node, grade_node, analyze_node

import json, time


# 1. 初始化图表
# 告诉 LangGraph，我们的状态结构是 AgentState
workflow = StateGraph(AgentState)

# 2. 添加节点 (Add Nodes)
# 给刚才写的函数起个名字，注册到图里
workflow.add_node("retriever", retrieve_node)
workflow.add_node("generator", generate_node)
workflow.add_node("grader", grade_node)
workflow.add_node("analyst", analyze_node)

# 3. 设置入口 (Entry Point)
# 只要一开始运行，就先去 retriever 节点
workflow.set_entry_point("retriever")

# 🌟 修改连线逻辑：Retrieve -> Analyst -> Generate
workflow.add_edge("retriever", "analyst")
workflow.add_edge("analyst", "generator")
workflow.add_edge("generator", "grader")

# 5. 添加条件边 (Conditional Edges) - 🌟 核心考点 🌟
# 这里不是由线条连接，而是由一个"路由函数"决定去哪

def decide_next_step(state: AgentState):
    """
    智能路由 + 熔断机制
    """
    grade = state.get("hallucination_grade")
    loop_step = state.get("loop_step", 0)
    
    # 1. 熔断检查 (Safety Check)
    # 如果已经重试了 3 次，强制停止，防止死循环
    if loop_step >= 3:
        print("--- 🛑 警告: 达到最大重试次数，强制结束 ---")
        return "end"

    # 2. 质量检查
    if grade == "useful":
        print("--- ✅ 决策: 质量合格 (Grounded) ---")
        return "end"
    else:
        print("--- 🔄 决策: 发现幻觉，重试检索 ---")
        return "retry"

workflow.add_conditional_edges(
    "grader",               # 从哪个节点出来开始判断？
    decide_next_step,       # 判断函数是谁？
    {                       # 路径映射表 (Mapping)
        "end": END,         # 如果函数返回 'end'，去 END (结束)
        "retry": "retriever"# 如果函数返回 'retry'，回 'retriever' (循环!)
    }
)

memory = MemorySaver()

# 把 checkpointer 传进去
app = workflow.compile(checkpointer=memory)