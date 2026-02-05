import base64
import os
import pandas as pd
from io import StringIO
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
load_dotenv()

# 1. 配置你的 Workspace 路径
WORKSPACE_DIR = "workspace/processed/demo_paper"
TABLES_DIR = os.path.join(WORKSPACE_DIR, "tables")
os.makedirs(TABLES_DIR, exist_ok=True)

# 初始化 LLM (只负责看图转文字，温度设为 0 保证精准)
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def image_to_csv(image_path, save_name="extracted_table.csv"):
    """
    核心 ETL 函数：图片 -> VLM -> CSV 字符串 -> 本地文件
    """
    print(f"--- 🔄 开始处理表格: {image_path} ---")
    
    base64_image = encode_image(image_path)
    
    # 🌟 Prompt: 强制要求输出纯 CSV 格式
    prompt = """
    You are a data entry expert. 
    Your task is to convert this image of a table into a CSV format.
    
    RULES:
    1. Output ONLY the CSV data. Do not add markdown code blocks (```csv), do not add explanations.
    2. Handle merged headers correctly by repeating parent headers or flattening them logicially.
    3. Ensure all numbers are preserved exactly as shown.
    4. If there are special symbols like "↓" or "(ours)", preserve them.
    """
    
    msg = HumanMessage(
        content=[
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
        ]
    )
    
    print("   🤖 正在请求 GPT-4o 进行结构化提取...")
    response = llm.invoke([msg])
    csv_content = response.content.strip()
    
    # 清理一下可能的 markdown 符号 (以防万一)
    if csv_content.startswith("```csv"):
        csv_content = csv_content.split("\n", 1)[1]
    if csv_content.endswith("```"):
        csv_content = csv_content.rsplit("\n", 1)[0]
        
    # 保存到文件系统
    save_path = os.path.join(TABLES_DIR, save_name)
    
    try:
        # 尝试用 Pandas 读取一下，验证格式是否合法
        df = pd.read_csv(StringIO(csv_content))
        print(f"   ✅ CSV 格式验证通过！形状: {df.shape}")
        print(f"   📄 前几行预览:\n{df.head()}")
        
        # 存盘
        df.to_csv(save_path, index=False)
        print(f"   💾 已保存至: {save_path}")
        return save_path
        
    except Exception as e:
        print(f"   ❌ CSV 解析失败: {e}")
        print("Raw Output:", csv_content)
        return None

# --- 测试区 ---
if __name__ == "__main__":
    # 请把你之前那张 Table 2 的截图路径填在这里
    # 比如: "CleanShot 2026-02-04 at 18.25.40@2x.jpg"
    test_image = "CleanShot 2026-02-04 at 23.17.51@2x.png" 
    
    if os.path.exists(test_image):
        image_to_csv(test_image, save_name="table_2.csv")
    else:
        print("请修改代码中的 test_image 路径！")