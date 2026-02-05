import fitz  # PyMuPDF
import io
import base64
from PIL import Image
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
load_dotenv()
# 配置
PDF_PATH = "./data/paper.pdf"
DB_PATH = "./chroma_db"

# 👇 【新增】定义垃圾话黑名单
REFUSAL_PHRASES = [
    "unable to analyze", 
    "does not contain", 
    "cannot see", 
    "no figure", 
    "not directly indicate",
    "text provided does not",
    "i cannot",
    "sorry, but"
]

def encode_image(image_bytes):
    """将图片字节流转换为 Base64 字符串，供 GPT-4o-mini 阅读"""
    return base64.b64encode(image_bytes).decode('utf-8')

def summarize_image(image_bytes, page_text): # <--- 🟢 新增 page_text 参数
    """
    让 VLM 看图，同时参考页面文字来确定图片的 ID (Figure X)
    """
    chat = ChatOpenAI(model="gpt-4o-mini", max_tokens=1024)
    img_base64 = encode_image(image_bytes)
    
    msg = HumanMessage(
        content=[
            {
                "type": "text", 
                "text": f"""
                You are a Research Data Extractor. 
                
                Context (Text from the same page):
                ---
                {page_text[:2000]}
                ---
                
                YOUR TASK:
                Analyze the provided image. It is extracted from a research paper.
                
                step 1: Identify the type. Is it a **Chart/Figure** (line plot, architecture diagram) or a **Table** (rows and columns of numbers)?
                
                step 2: Generate the output based on the type.
                
                --- IF IT IS A CHART/FIGURE ---
                1. Identify the Figure Label (e.g., "Figure 1").
                2. Describe the visual content in detail.
                3. Mention key trends (e.g., "Accuracy increases with epochs").
                
                --- IF IT IS A TABLE ---
                1. Identify the Table Label (e.g., "Table 1").
                2. 🛑 CRITICAL: Transcribe the table content into a **Markdown Table** format.
                3. Ensure all numbers are preserved exactly as shown.
                4. Keep the output clean.
                
                Output Format:
                Start directly with the Label (e.g., "**Table 1:** ...").
                """
            },
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{img_base64}"},
            },
        ]
    )
    
    response = chat.invoke([msg])
    return response.content
def ingest_multimodal():
    print("--- 🚀 开始多模态数据处理 (Multimodal ETL) ---")
    
    # 1. 处理文本 (和之前一样)
    print("--- Phase 1: Processing Text ---")
    doc = fitz.open(PDF_PATH)
    text_docs = []
    
    for page_num, page in enumerate(doc):
        text = page.get_text()
        # 附带页码元数据，方便回溯
        text_docs.append(Document(page_content=text, metadata={"source": "text", "page": page_num + 1}))

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    all_splits = text_splitter.split_documents(text_docs)
    print(f"✅ 文本切分完成: {len(all_splits)} chunks")

    # --- Phase 2: Processing Images (Vision) ---
    print("--- Phase 2: Processing Images (Hybrid Strategy) ---")
    image_docs = []
    image_count = 0
    
    # 遍历每一页
    for page_num, page in enumerate(doc):
        #先获取这一页的文本：
        page_text = page.get_text()
        # 安全限制
        if image_count >= 7:
            print("🛑 达到演示限制 (7张图)，停止处理。")
            break

        # 策略 A: 尝试直接提取图片对象 (针对位图/JPG)
        image_list = page.get_images(full=True)
        
        if image_list:
            print(f"📄 第 {page_num+1} 页: 发现 {len(image_list)} 张嵌入图片 -> 执行 Plan A (提取)")
            for img_index, img in enumerate(image_list):
                if image_count >= 7: break
                
                try:
                    xref = img[0]
                    base_image = doc.extract_image(xref)
                    image_bytes = base_image["image"]
                    
                    # 只有大于 5KB 的图才处理，忽略那种只是装饰的小图标
                    if len(image_bytes) > 5120: 
                        img_base64 = encode_image(image_bytes)
                        print(f"   👀 [Plan A] 分析图片对象 {img_index+1}...")
                        image_summary = summarize_image(image_bytes,page_text)
                        is_garbage=False
                        for phrase in REFUSAL_PHRASES:
                            if phrase in image_summary.lower():
                                is_garbage=True
                                break
                        if is_garbage:
                            print(f"   🗑️ [Filter] 检测到无效描述，跳过: {image_summary[:30]}...")
                            continue
                        
                        doc_content = f"[IMAGE DESCRIPTION from Page {page_num+1} (Extracted)]: {image_summary}"
                        image_docs.append(Document(page_content=doc_content, 
                        metadata={
            "source": "image_extracted", 
            "page": page_num + 1,
            "image_base64": img_base64  # 🟢 2. 【关键】把它存进去！
        }))
                        image_count += 1
                except Exception as e:
                    print(f"   ❌ 提取失败: {e}")

        # 策略 B: 如果这页没提取到图片，但可能有矢量图 -> 执行 Plan B (整页截图)
        else:
            # 这里的逻辑可以优化：比如只对包含 "Figure" 关键词的页面截图
            # 为了演示简单，如果 Plan A 没拿到图，我们就把整页当成一张图看
            print(f"📄 第 {page_num+1} 页: 未发现嵌入图片 -> 执行 Plan B (整页渲染)")
            
            try:
                print(f"   📸 [Plan B] 正在渲染整页快照...")
                # Matrix(2, 2) 表示放大 2 倍，提高清晰度，否则字太小 GPT 看不清
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2)) 
                image_bytes = pix.tobytes("png") # 转成 PNG 字节流
                
                print(f"   👀 [Plan B] 分析整页快照...")
                img_base64 = encode_image(image_bytes)
                image_summary = summarize_image(image_bytes,page_text)

                is_garbage=False
                for phrase in REFUSAL_PHRASES:
                    if phrase in image_summary.lower():
                        is_garbage=True
                        break
                if is_garbage:
                    print(f"   🗑️ [Filter] 检测到无效描述，跳过: {image_summary[:30]}...")
                    continue

                doc_content = f"[PAGE SNAPSHOT from Page {page_num+1} (Rendered)]: {image_summary}"
                image_docs.append(Document(page_content=doc_content, metadata={"source": "page_snapshot", "page": page_num + 1,"image_base64": img_base64}))
                image_count += 1
                
            except Exception as e:
                print(f"   ❌ 渲染失败: {e}")
           
    # 3. 混合存储
    print("--- Phase 3: Merging & Indexing ---")
    final_docs = all_splits + image_docs
    
    # 存入向量库
    vectorstore = Chroma.from_documents(
        documents=final_docs,
        embedding=OpenAIEmbeddings(),
        persist_directory=DB_PATH
    )
    print(f"🎉 全部入库完成！共 {len(final_docs)} 条数据 (文本+图片描述)")

if __name__ == "__main__":
    ingest_multimodal()