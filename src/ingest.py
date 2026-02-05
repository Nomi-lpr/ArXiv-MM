from dotenv import load_dotenv
load_dotenv()
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

# 1. 配置路径
PDF_PATH = "./data/paper.pdf"
DB_PATH = "./chroma_db" # 向量数据库存在本地的这个文件夹里

def ingest_data():
    print("--- 🚀 开始数据处理 (ETL) ---")
    
    # Check if file exists
    if not os.path.exists(PDF_PATH):
        print(f"❌ 错误: 没找到文件 {PDF_PATH}。请先下载一个 PDF 放进去！")
        return

    # A. 加载 (Load)
    print("--- 1. Loading PDF... ---")
    loader = PyPDFLoader(PDF_PATH)
    docs = loader.load()
    print(f"--- Loaded {len(docs)} pages ---")

    # B. 切分 (Split)
    # 这一步是算法调优的重点。
    # chunk_size=1000: 每个块约 1000 个字符
    # chunk_overlap=200: 块之间重叠 200 字符，防止上下文在切分处丢失
    print("--- 2. Splitting text... ---")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        #chunksize关键参数，对于学术论文，段落较长，500-1000 是一个平衡点。
        # 太小会切断逻辑，太大会包含过多无关噪声。
        chunk_overlap=200
    )
    splits = text_splitter.split_documents(docs)
    print(f"--- Created {len(splits)} chunks ---")

    # C. 嵌入与存储 (Embed & Store)
    print("--- 3. Embedding & Saving to ChromaDB... ---")
    # 使用 OpenAI 的 Embedding 模型将文本转化为向量
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=OpenAIEmbeddings(),
        persist_directory=DB_PATH # 持久化保存
    )
    print("--- ✅ 数据入库完成！ ---")

if __name__ == "__main__":
    ingest_data()