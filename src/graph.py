from langgraph.graph import StateGraph, START, END
from src.state import AgentState
from src.nodes import (
    supervisor_node,
    text_node,
    table_node,
    visual_node,
    lead_scientist_node
)

# ==========================================
# 初始化持久化存储 (Checkpoint)，支持多轮对话
# ==========================================
# 需安装: pip install langgraph-checkpoint-sqlite
# 未安装则 memory=None，图仍可运行但无跨轮次记忆
try:
    import sqlite3
    from langgraph.checkpoint.sqlite import SqliteSaver
    _conn = sqlite3.connect("checkpoints.sqlite", check_same_thread=False)
    memory = SqliteSaver(_conn)
except ImportError:
    memory = None

# ==========================================
# 1. 初始化图结构
# ==========================================
workflow = StateGraph(AgentState)

# ==========================================
# 2. 添加节点 (Add Nodes)
# ==========================================
workflow.add_node("Supervisor", supervisor_node)
workflow.add_node("Text_Analyst", text_node)
workflow.add_node("Table_Analyst", table_node)
workflow.add_node("Visual_Analyst", visual_node)
workflow.add_node("Lead_Scientist", lead_scientist_node)

# ==========================================
# 3. 定义边 (Add Edges)
# ==========================================

# 3.1 入口 -> 大脑
workflow.add_edge(START, "Supervisor")

# 3.2 大脑 -> 专家 (条件路由)
# 依据 state["next_step"] 的值决定去哪
workflow.add_conditional_edges(
    "Supervisor",
    lambda x: x["next_step"], # 路由函数：读取 next_step 字段
    {
        "Text_Analyst": "Text_Analyst",
        "Table_Analyst": "Table_Analyst",
        "Visual_Analyst": "Visual_Analyst",
        "Lead_Scientist": "Lead_Scientist",
    }
)

# 3.3 专家 -> 大脑 (回环 Loop)
# 专家干完活后，必须汇报给 Supervisor，由 Supervisor 更新状态并决定下一步
workflow.add_edge("Text_Analyst", "Supervisor")
workflow.add_edge("Table_Analyst", "Supervisor")
workflow.add_edge("Visual_Analyst", "Supervisor")

# 3.4 主笔 -> 结束 (End)
# Lead Scientist 输出最终结论后，流程结束
workflow.add_edge("Lead_Scientist", END)

# ==========================================
# 4. 编译图 (Compile)
# ==========================================
app = workflow.compile(checkpointer=memory)
# 如果安装了 graphviz，可以取消注释下面这行来生成架构图 png
app.get_graph().draw_mermaid_png(output_file_path="graph_architecture.png")