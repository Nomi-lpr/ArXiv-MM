import pandas as pd
from langchain_experimental.tools import PythonAstREPLTool
from langchain_core.tools import Tool

# 1. 准备本地环境 (Local Context)
# 我们把 pandas 预先注入进去，Agent 就不用自己 import pandas 了
# 我们还可以注入 workspace 的路径，方便 Agent 找文件
local_context = {
    "pd": pd,
    "WORKSPACE_PATH": "workspace/processed/demo_paper/tables"
}

# 2. 初始化 Python REPL 工具
# 这是一个沙盒环境（虽然是在本地跑），Agent 可以在里面执行 Python 代码
python_repl = PythonAstREPLTool(locals=local_context)

# 3. 封装成 Agent 可用的 Tool
# 我们给它一个很明确的 Description，告诉 Agent 什么时候用它
table_analysis_tool = Tool(
    name="python_interpreter",
    description="""
    Use this tool to execute Python code for data analysis.
    Essential for reading CSV files, performing calculations (mean, delta, etc.), and filtering data.
    
    PRE-LOADED VARIABLES:
    - `pd`: The pandas library is already imported.
    - `WORKSPACE_PATH`: Path to the folder containing CSV tables (e.g., 'workspace/processed/demo_paper/tables').
    
    EXAMPLE USAGE:
    df = pd.read_csv(f"{WORKSPACE_PATH}/table_2.csv")
    print(df.head())
    """,
    func=python_repl.run
)

# 导出工具列表
ALL_TOOLS = [table_analysis_tool]