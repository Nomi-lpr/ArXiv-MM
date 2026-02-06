from dotenv import load_dotenv
load_dotenv()  # 这行要在 OpenAIEmbeddings() 之前
import os
import pandas as pd
import base64
import subprocess
import tempfile
from langchain.tools import tool
from langchain_experimental.utilities import PythonREPL
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings



# ==========================================
# 1. 配置区域
# ==========================================

# 向量库持久化路径 (必须与 ingest.py 中定义的 output_base_dir + "/chroma_db" 保持一致)
# 假设你处理的是 paper_001
VECTOR_DB_PATH = "./workspace/papers/paper_001/chroma_db"

# 初始化 Python 沙盒环境
python_repl = PythonREPL()

# ==========================================
# 2. 数据分析工具 (供 Table Analyst 使用)
# ==========================================

@tool
def execute_pandas_code(code: str):
    """
    A Python shell tool. Use this to execute python commands.
    The tool has access to pandas as 'pd'.

    IMPORTANT:
    1. You must `print(...)` the final result to see it.
    2. Use absolute paths or paths provided in the file_env.
    3. 在生产环境中，此工具会通过 Docker 沙盒运行，以隔离文件系统和网络。
    """
    # 简单防御：空代码直接返回
    if not code or not code.strip():
        return "No code to execute."

    # 宿主 workspace 路径 -> 容器内 /workspace/，否则 Docker 内读不到 CSV
    workspace_papers = os.path.abspath("./workspace/papers").replace("\\", "/").rstrip("/")
    code_for_docker = code.replace(workspace_papers + "/", "/workspace/").replace(workspace_papers, "/workspace")
    code_for_docker = code_for_docker.replace("./workspace/papers/", "/workspace/").replace("workspace/papers/", "/workspace/")

    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tmp:
            script_path = tmp.name
            tmp.write("import pandas as pd\n")
            tmp.write(code_for_docker)

        workspace_papers = os.path.abspath("./workspace/papers")

        docker_cmd = [
            "docker", "run", "--rm",
            "--network=none",        # 禁用网络，防止外泄
            "--cpus=1",              # 限制 CPU
            "-m", "1g",              # 限制内存
            "-v", f"{workspace_papers}:/workspace:ro",               # 只读挂载数据
            "-v", f"{script_path}:/app/snippet.py:ro",               # 只读挂载代码
            "arxiv-mm-pandas-sandbox",                               # 需要你预先构建的镜像名
            "python", "/app/run_pandas.py", "/app/snippet.py",
        ]

        try:
            completed = subprocess.run(
                docker_cmd,
                capture_output=True,
                text=True,
                timeout=60,
            )
        except FileNotFoundError:
            # docker 不存在时的友好提示（例如本地开发机还没装 Docker）
            return "Error: `docker` not found on this system. Please install Docker or switch back to the local PythonREPL implementation."

        if completed.returncode != 0:
            # 将 stderr 返回给调用方，便于调试
            err = completed.stderr.strip()
            return f"Docker execution failed (exit {completed.returncode}): {err}"

        # 正常情况下返回 stdout
        output = completed.stdout.strip()
        return output or "[No output from code]"

    except subprocess.TimeoutExpired:
        return "Error: Docker execution timed out."
    except Exception as e:
        return f"Error executing code in Docker sandbox: {e}"
    finally:
        # 清理临时文件
        try:
            if "script_path" in locals() and os.path.exists(script_path):
                os.remove(script_path)
        except Exception:
            pass

@tool
def read_csv_head(filepath: str):
    """
    读取 CSV 文件的前 5 行，用于了解数据结构 (列名、数据类型)。
    在编写 Pandas 代码前，**必须**先调用此工具查看表头。
    输入应该是 CSV 文件的路径。
    """
    try:
        if not os.path.exists(filepath):
            return f"Error: File not found at {filepath}"
        
        # 使用 utf-8-sig 防止中文乱码
        df = pd.read_csv(filepath, encoding='utf-8-sig')
        return f"Columns: {list(df.columns)}\n\nFirst 5 rows:\n{df.head().to_markdown()}"
    except Exception as e:
        return f"Error reading CSV: {e}"

# ==========================================
# 3. 文献检索工具 (供 Text Analyst 使用)
# ==========================================

# 初始化向量库连接
# 注意：Embedding 模型必须与 ingest.py 中使用的完全一致
# 如果你之前用了 SiliconFlow 的模型，这里也要配置对应的参数
embedding_model = OpenAIEmbeddings() 

if os.path.exists(VECTOR_DB_PATH):
    vectorstore = Chroma(
        persist_directory=VECTOR_DB_PATH, 
        embedding_function=embedding_model,
        collection_name="paper_rag"
    )
else:
    # 防止第一次运行还没 ingest 时报错
    vectorstore = None
    print(f"[Warning] Vector DB not found at {VECTOR_DB_PATH}. Please run ingest.py first.")

@tool
def retrieve_paper_content(query: str):
    """
    检索论文的文本内容。
    当用户询问论文的概念、贡献、方法论、摘要或非图表细节时，使用此工具。
    输入应该是具体的查询问题 (Query)。
    """
    if not vectorstore:
        return "Error: Vector database not initialized. Please ask the user to run ingestion first."

    try:
        # 检索最相关的 5 个片段
        # k=5 可以根据需要调整
        docs = vectorstore.similarity_search(query, k=5)
        
        # 格式化返回结果
        context = ""
        for i, doc in enumerate(docs):
            source = doc.metadata.get("source", "unknown")
            # 如果是图表描述，带上 file_path 方便回溯
            file_info = f"(File: {doc.metadata.get('file_path', 'N/A')})" if source != 'text' else ""
            
            context += f"[片段 {i+1} | Source: {source} {file_info}]:\n{doc.page_content}\n---\n"
            
        return context
    except Exception as e:
        return f"检索失败: {e}"

# ==========================================
# 4. 视觉辅助工具 (供 Visual Analyst 节点内部调用)
# ==========================================
# 注意：这不是 @tool，因为 LLM 不需要知道如何编码图片，
# 而是 visual_node 函数在构建 Prompt 时自动调用的。

def encode_image_to_base64(image_path):
    """
    辅助函数：将本地图片转换为 Base64 字符串。
    用于将图片传给 GPT-4o / Qwen2-VL。
    """
    try:
        if not os.path.exists(image_path):
            return None
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    except Exception as e:
        print(f"Error encoding image: {e}")
        return None