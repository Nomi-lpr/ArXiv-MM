import os
import base64
import requests
from dotenv import load_dotenv

# 加载 .env 里的 API_KEY
load_dotenv()

# 配置 API 
# 建议在 .env 中设置 SILICONFLOW_API_KEY
API_KEY = os.getenv("SILICONFLOW_API_KEY")
# 如果使用其他服务商，请更换此 URL
BASE_URL = "https://api.siliconflow.cn/v1/chat/completions"

def encode_image(image_path: str) -> str:
    """将图片转换为 Base64 编码"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def run_internvl_api(image_path: str) -> str:
    """
    [视觉感知工具] 
    利用 InternVL2-26B API 将复杂的科研图表强制还原为 Markdown 表格数据。
    """
    if not API_KEY:
        return "Error: SILICONFLOW_API_KEY not found in environment variables."

    print(f"--- 📡 正在外接 InternVL2 大脑解析图表: {os.path.basename(image_path)} ---")
    
    try:
        base64_image = encode_image(image_path)
        
        # 🌟 这里的指令不是为了“求它变聪明”，而是定义“输出规格”
        # 我们要求它必须输出 Markdown Table，方便后续 Pandas 处理
        prompt = """Please convert the numerical data in this chart into a standard Markdown table. 
        - Ensure all axes labels (X and Y) and legend names are captured as columns/rows.
        - Preserve the exact numbers.
        - Output ONLY the Markdown table. No conversational text."""

        payload = {
            "model": "vendor-a/OpenGVLab/InternVL2-26B", # 26B 是性价比和准确率的平衡点
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url", 
                            "image_url": {"url": f"data:image/png;base64,{base64_image}"}
                        }
                    ]
                }
            ],
            "temperature": 0.0,
            "max_tokens": 1024
        }

        headers = {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json"
        }

        response = requests.post(BASE_URL, json=payload, headers=headers)
        response.raise_for_status() # 检查请求是否成功
        
        result = response.json()['choices'][0]['message']['content']
        print(f"   ✅ [Perception Success] 数据提取完毕。")
        return result

    except Exception as e:
        error_msg = f"Visual Tool Error: {str(e)}"
        print(f"   ❌ {error_msg}")
        return error_msg

# --- 单元测试区 ---
if __name__ == "__main__":
    # 测试你的 Figure 2(e) 路径
    test_fig = "CleanShot 2026-02-05 at 11.26.18@2x.png" 
    if os.path.exists(test_fig):
        table_data = run_internvl_api(test_fig)
        print("\n--- 📊 提取出的结构化表格 ---")
        print(table_data)
    else:
        print(f"找不到测试图片: {test_fig}")