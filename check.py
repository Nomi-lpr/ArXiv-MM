from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
load_dotenv()
# 1. 连接数据库
DB_PATH = "./chroma_db"
vectorstore = Chroma(
    persist_directory=DB_PATH, 
    embedding_function=OpenAIEmbeddings(model="text-embedding-3-small")
)

def inspect_tables():
    print("--- 🔍 数据库内容大检查 ---")
    
    # 2. 获取数据库里所有的文档
    # Chroma 的 get 方法可以拉取所有数据
    all_data = vectorstore.get() 
    
    ids = all_data["ids"]
    metadatas = all_data["metadatas"]
    documents = all_data["documents"]
    
    print(f"📊 数据库总条目数: {len(ids)}")
    
    table_count = 0
    markdown_tables = []
    
    # 3. 遍历查找包含 Markdown 表格的内容
    for i, content in enumerate(documents):
        # 我们的 Prompt 规定表格以 "**Table" 开头，或者包含 Markdown 表格符号 "|"
        if "**Table" in content or ("|" in content and "---" in content):
            table_count += 1
            source = metadatas[i].get("source", "unknown")
            page = metadatas[i].get("page", "unknown")
            
            print(f"\n📝 [发现表格 #{table_count}] Source: {source} | Page: {page}")
            print(f"内容预览:\n{content[:150]}...") # 只打印前150个字
            
    print(f"\n--- 🏁 统计结果: 共发现 {table_count} 个表格 ---")

if __name__ == "__main__":
    inspect_tables()