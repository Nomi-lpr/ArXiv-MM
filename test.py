# test_table_node.py
from dotenv import load_dotenv
load_dotenv()  # must run before any import that uses OPENAI_API_KEY

from src.state import AgentState
from src.nodes import table_analyst_node
from langchain_core.messages import HumanMessage

# 模拟 State
mock_state = {
    "messages": [
        HumanMessage(content="Calculate the FID improvement of 'SiT-XL/2 + REG (ours)' at 800 epochs compared to 'SiT-XL/2 + REPA'.")
    ]
}

print("--- 开始测试 Table Analyst Node ---")
result = table_analyst_node(mock_state)

print("\n--- 最终输出 ---")
print(result["generated_answer"])