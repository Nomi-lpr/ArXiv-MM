from dotenv import load_dotenv
load_dotenv()
import os
import pandas as pd
import io
import json
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import fitz  # PyMuPDF
import base64
import re
import shutil
import numpy as np
from PIL import Image
from io import BytesIO
from openai import OpenAI
from ultralytics import YOLO
from huggingface_hub import hf_hub_download

# ==========================================
# 1. 全局配置与模型加载
# ==========================================

# VLM (视觉大模型) 配置，用于 OCR 和 读图
BASE_URL = "https://api.siliconflow.cn/v1"
MODEL_NAME = "Qwen/Qwen2-VL-72B-Instruct" 

# 初始化 API Client
client = OpenAI(
    base_url=BASE_URL,
    api_key=os.getenv("SILICONFLOW_API_KEY"),
)

def load_yolo_model():
    """
    自动从 HuggingFace 镜像站下载并加载 YOLOv8 DocLayNet 模型
    """
    print("[*] 正在检查并加载 YOLOv8 版面分析模型 (DocLayNet)...")
    try:
        # 下载模型权重文件 (会自动利用 hf-mirror.com)
        model_path = hf_hub_download(
            repo_id="neuralshift/doc-layout-yolov8s",
            filename="weights/best.pt" 
        )
        print(f"[*] 模型路径: {model_path}")
        # 加载 YOLO 模型
        model = YOLO(model_path)
        return model
    except Exception as e:
        print(f"[!] 模型加载失败: {e}")
        print("请检查网络或是否安装了 ultralytics 和 huggingface_hub")
        exit(1)

# 全局单例模型，避免重复加载
layout_model = load_yolo_model()

embedding_model = OpenAIEmbeddings() 

def save_to_vector_db(pdf_text, figures_metadata, tables_metadata, persist_dir):
    """
    将 PDF 正文和图表描述存入 Chroma 向量库
    """
    print(f"\n[*] 正在构建向量索引 (Vector Index)...")
    
    docs = []
    
    # 1. 处理 PDF 正文 (Chunking)
    # 按照 1000 字符切分，保留 200 上下文
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    text_chunks = text_splitter.split_text(pdf_text)
    
    for i, chunk in enumerate(text_chunks):
        docs.append(Document(
            page_content=chunk,
            metadata={"source": "text", "chunk_id": i}
        ))
        
    # 2. 处理图表描述 (Figure Metadata)
    #  生成 JSON 描述(元数据)存入向量库
    for fig in figures_metadata:
        # content 是那段生成的描述 txt
        # metadata 里必须包含 'file_path'，这样 Agent 检索到后才能找到物理文件
        docs.append(Document(
            page_content=f"Image/Figure Description: {fig['description']}",
            metadata={
                "source": "figure", 
                "file_path": fig['file_path'], # 关键：物理路径
                "fig_id": fig['id']
            }
        ))
        
    # 3. 处理表格描述 (Table Metadata)
    for tbl in tables_metadata:
        docs.append(Document(
            page_content=f"Table Content Summary: {tbl['description']}", # 这里的 description 可以是表头+前几行
            metadata={
                "source": "table",
                "file_path": tbl['file_path'], # 关键：物理路径 (csv path)
                "tbl_id": tbl['id']
            }
        ))
    
    # 4. 存入 / 追加到 Chroma
    # 使用持久化目录 + 固定 collection_name，将多篇论文累积写入同一向量库
    vectorstore = Chroma(
        collection_name="paper_rag",
        embedding_function=embedding_model,
        persist_directory=persist_dir,  # 数据会保存在本地文件夹
    )
    vectorstore.add_documents(docs)
    print(f"    [√] 已存入向量库: {len(docs)} 个片段（本次追加）")
    return vectorstore

# ==========================================
# 2. Vision API 工具函数 (眼睛)
# ==========================================

def encode_image_to_base64(image_path):
    """读取本地图片转 Base64"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def call_vision_api(image_path, prompt):
    """通用视觉模型调用函数"""
    b64_image = encode_image_to_base64(image_path)
    
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{b64_image}"
                            }
                        }
                    ]
                }
            ],
            temperature=0.1, # 低温以保证格式稳定
        )
        return completion.choices[0].message.content
    except Exception as e:
        print(f"[Error] API 调用失败: {e}")
        return None

def image_to_markdown_table(image_path):
    """Task: 表格图片 -> Markdown"""
    prompt = (
        "你是一个专业的科研数据助理。请将这张图片中的表格转换为标准的 Markdown 格式。"
        "要求："
        "1. 严格保留表格结构，不要合并单元格。"
        "2. 不要输出任何解释性文字，只输出 Markdown 代码。"
        "3. 如果表头有单位，请包含在内。"
    )
    return call_vision_api(image_path, prompt)

def image_to_caption_desc(image_path):
    """Task: 统计图 -> 深度描述"""
    prompt = (
        "请详细描述这张科研论文插图。"
        "1. 提取图表的类型（如折线图、热力图）。"
        "2. 描述 X 轴和 Y 轴的含义。"
        "3. 总结图表展示的主要趋势或关键数据点。"
        "这有助于缺少数据分析能力的用户理解其核心含义。"
    )
    return call_vision_api(image_path, prompt)

def summarize_table_markdown(md_content: str):
    """
    Task: 基于表格的 Markdown 内容生成一句话摘要，用于向量库索引。
    只返回一小段自然语言，不包含表格本身。
    """
    prompt = (
        "下面是一张科研论文中的表格，以 Markdown 格式给出。\n\n"
        f"{md_content}\n\n"
        "请用**一句话**（不超过 50 个中文字符）概括该表格的核心含义和主要对比结论。"
        "不要重复表格内容，不要输出表格，只输出这一句话。"
    )
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                ],
            }],
            temperature=0.2,
        )
        summary = completion.choices[0].message.content if completion.choices else ""
        return summary.strip() if summary else None
    except Exception as e:
        print(f"[Error] 表格摘要生成失败: {e}")
        return None

# ==========================================
# 3. 几何与版面检测 (大脑)
# ==========================================

def detect_layout_elements(page):
    """
    使用 YOLOv8 检测页面上的 Table 和 Figure
    """
    # 1. PyMuPDF Page -> PIL Image (内存操作)
    pix = page.get_pixmap()
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    
    # 2. YOLO 推理
    results = layout_model.predict(img, conf=0.25, verbose=False)
    result = results[0]
    
    elements = []
    
    # 3. 解析结果
    for box in result.boxes:
        xyxy = box.xyxy[0].tolist() # [x0, y0, x1, y1]
        cls_id = int(box.cls[0])
        cls_name = result.names[cls_id]
        
        # 筛选我们需要的目标
        target_type = None
        
        # DocLayNet 的标签通常包含: Picture, Table, Text, Title, Footer, Header...
        name_lower = cls_name.lower()
        if 'table' in name_lower:
            target_type = 'Table'
        elif any(x in name_lower for x in ['picture', 'figure', 'image']):
            target_type = 'Figure'
            
        if target_type:
            elements.append({
                'type': target_type,
                'bbox': xyxy
            })
            
    return elements

def refine_bbox_with_text(page, bbox):
    """
    使用 PDF 文本层校准 YOLO 的检测框 (Text Snapping)
    解决表格左右切边不准、误含邻近表格的问题
    """
    # 1. 获取粗糙框
    rx0, ry0, rx1, ry1 = bbox
    rough_rect = fitz.Rect(rx0, ry0, rx1, ry1)
    
    # 2. 获取页面所有文本块 (x0, y0, x1, y1, text, block_no, block_type)
    blocks = page.get_text("blocks")
    
    included_blocks = []
    
    for b in blocks:
        # 过滤掉非文本块（如图片背景）
        if b[6] != 0: continue 
            
        b_rect = fitz.Rect(b[:4])
        
        # 3. 计算交集区域 (Intersection)
        intersect = rough_rect & b_rect
        if intersect.is_empty:
            continue
            
        # 4. 关键判断：只有当文本块的大部分(>50%)都在框内时，才算作该表格的一部分
        # 这能有效剔除隔壁表格“蹭”进来的一点点边缘
        overlap_ratio = intersect.get_area() / b_rect.get_area()
        
        if overlap_ratio > 0.5:
            included_blocks.append(b_rect)
    
    # 5. 如果找到了关联文本块，就根据它们重新计算边界 (Elastic Snap)
    if included_blocks:
        x0 = min([b.x0 for b in included_blocks])
        y0 = min([b.y0 for b in included_blocks])
        x1 = max([b.x1 for b in included_blocks])
        y1 = max([b.y1 for b in included_blocks])
        return [x0, y0, x1, y1]
    
    # 如果没找到文本（可能是纯图表格），则回退使用原始框
    return bbox

def find_caption_and_id(page, element_bbox, element_type):
    """
    根据几何位置匹配 Caption 并提取 ID (如 "1", "2")
    Table: 标题在上方
    Figure: 标题在下方
    """
    text_blocks = page.get_text("blocks")
    x0, y0, x1, y1 = element_bbox
    
    search_range = 100 # 向外搜索 100 像素
    found_text = ""
    
    if element_type == 'Table':
        # 向上搜
        search_rect = fitz.Rect(x0, y0 - search_range, x1, y0)
    else:
        # 向下搜
        search_rect = fitz.Rect(x0, y1, x1, y1 + search_range)
        
    for b in text_blocks:
        # b: (x0, y0, x1, y1, "text", ...)
        b_rect = fitz.Rect(b[:4])
        if b_rect.intersects(search_rect):
            found_text += b[4] + " "
            
    # 正则提取 ID
    pattern = r"Table\s+(\d+)" if element_type == "Table" else r"Fig(?:ure)?\.?\s+(\d+)"
    match = re.search(pattern, found_text, re.IGNORECASE)
    
    detected_id = match.group(1) if match else "unknown"
    return detected_id, found_text.strip()

import pandas as pd
import io

def convert_md_to_csv(md_content, output_csv_path):
    """
    [优化版] 鲁棒的 Markdown 转 CSV 函数
    能够自动处理：
    1. VLM 生成的 Markdown 代码块标记
    2. 表格分隔行 (|---|)
    3. 行列数不一致的情况 (自动截断或补齐)
    4. 两端的无效管道符
    """
    try:
        # 1. 清洗 Markdown 标记
        cleaned_md = md_content.replace("```markdown", "").replace("```", "").strip()
        
        lines = cleaned_md.split('\n')
        parsed_rows = []
        
        # 2. 逐行解析
        for line in lines:
            line = line.strip()
            if not line: continue
            
            # 跳过分隔行 (含有 --- 的行)
            if set(line.replace('|', '').strip()) <= {'-'}:
                continue
                
            # 按管道符分割
            # Markdown 表格通常是 | col1 | col2 |，split('|') 会产生首尾空字符串
            cells = [c.strip() for c in line.split('|')]
            
            # 清洗首尾的空单元格 (这是由 Markdown 两端的 | 造成的)
            # 如果列表非空且第一个是空串，删掉
            if len(cells) > 0 and cells[0] == '':
                cells.pop(0)
            # 如果列表非空且最后一个是空串，删掉
            if len(cells) > 0 and cells[-1] == '':
                cells.pop(-1)
                
            if cells: # 只有非空行才加入
                parsed_rows.append(cells)

        if not parsed_rows:
            print(f"    [!] 警告: 未提取到有效表格数据")
            return False

        # 3. 强制对齐逻辑 (解决 Expected 6 fields, saw 9)
        header = parsed_rows[0]
        num_cols = len(header)
        
        normalized_data = []
        for row in parsed_rows[1:]:
            current_len = len(row)
            if current_len == num_cols:
                normalized_data.append(row)
            elif current_len > num_cols:
                # 如果多了，截断多余的 (通常是 VLM 幻觉出的空列)
                normalized_data.append(row[:num_cols])
            else:
                # 如果少了，用空字符串补齐
                normalized_data.append(row + [''] * (num_cols - current_len))

        # 4. 生成 DataFrame
        df = pd.DataFrame(normalized_data, columns=header)
        
        # 再次清洗：去除全是空的列或行
        df.dropna(axis=1, how='all', inplace=True)
        df.dropna(axis=0, how='all', inplace=True)
        
        # 保存
        df.to_csv(output_csv_path, index=False, encoding='utf-8-sig') # sig 用于兼容 Excel 打开中文
        print(f"    [√] CSV转换成功: {output_csv_path}")
        return True

    except Exception as e:
        print(f"    [!] CSV转换失败: {e}")
        # 即使失败了，也不要让整个程序崩溃，返回 False 即可
        return False


def image_to_chart_data(image_path):
    """
    图表 -> JSON 数据
    能够处理包含多个子图 (Subplots) 的复杂图片
    """
    prompt = (
        "你是一个科研数据提取专家。请分析这张图片，它可能包含一个或多个子图（例如 (a), (b), (c)）。"
        "请为每一个子图提取关键数据，并以标准的 **JSON 格式** 输出。"
        "JSON 结构要求如下："
        "{"
        "  'subplots': ["
        "    {"
        "      'title': '子图标题或编号 (如 (a) Correlation)',"
        "      'type': '图表类型 (如 Scatter Plot, Line Chart, Bar Chart)',"
        "      'x_axis_label': 'X轴名称',"
        "      'y_axis_label': 'Y轴名称',"
        "      'data': ["
        "         {'x': '数据点X值', 'y': '数据点Y值', 'label': '图例名称(如果有)'},"
        "         ..."
        "      ],"
        "      'summary': '一句话总结该子图的趋势'"
        "    },"
        "    ..."
        "  ]"
        "}"
        "重要提示："
        "1. 如果图中有具体数值标注，必须准确提取。"
        "2. 如果是折线图/散点图,请尽你所能对标明的真实数据点根据坐标轴估算大概数值,不要自己随便拟合数据点，未标注的点就不记录。"
        "3. 即使有多个子图，也要全部提取，不要遗漏。"
        "4. 只输出 JSON 字符串，不要包含 ```json 包裹。"
    )
    return call_vision_api(image_path, prompt)

def strip_markdown_json(raw: str) -> str:
    """去掉 VLM 可能返回的 Markdown 代码块包裹，得到纯 JSON 字符串。"""
    s = raw.strip()
    if s.startswith("```"):
        # 去掉首行 ```json 或 ```
        first_newline = s.find("\n")
        if first_newline != -1:
            s = s[first_newline + 1:]
        if s.rstrip().endswith("```"):
            s = s[: s.rstrip().rfind("```")]
        s = s.strip()
    return s


def save_json_to_csvs(json_str, output_dir, fig_id):
    """
    将 VLM 提取的 JSON 数据拆解并保存为多个 CSV 文件
    """
    try:
        # 1. 清洗 JSON 字符串 (防止模型输出 ```json)
        cleaned_json = strip_markdown_json(json_str)
        data = json.loads(cleaned_json)
        
        saved_files = []
        
        # 2. 遍历子图
        subplots = data.get('subplots', [])
        if not subplots:
            # 兼容旧逻辑或单图结构
            subplots = [data] if 'data' in data else []
            
        for idx, subplot in enumerate(subplots):
            # 获取子图名称作为文件名后缀
            title = subplot.get('title', f'sub_{idx}').replace(" ", "_").replace("/", "-")
            # 清洗非法字符
            title = re.sub(r'[\\/*?:"<>|]', "", title)
            
            points = subplot.get('data', [])
            if not points: continue
            
            # 3. 转换为 DataFrame
            df = pd.DataFrame(points)
            
            # 4. 保存 CSV
            csv_filename = f"fig_{fig_id}_{title}.csv"
            csv_path = os.path.join(output_dir, csv_filename)
            df.to_csv(csv_path, index=False, encoding='utf-8-sig')
            saved_files.append(csv_filename)
            
        return saved_files
        
    except json.JSONDecodeError:
        print(f"    [!] JSON 解析失败，模型可能输出了非 JSON 格式。")
        # 可以在这里把错误的 raw content 保存下来 debug
        return []
    except Exception as e:
        print(f"    [!] 保存 CSV 失败: {e}")
        return []
# ==========================================
# 4. 主流程 (ETL Pipeline)
# ==========================================

def ingest_paper(pdf_path, output_base_dir):
    """
    执行完整的 ETL：PDF -> 检测 -> 裁剪 -> 识别 -> 存文件
    """
    # 1. 创建目录结构
    if not os.path.exists(output_base_dir):
        os.makedirs(output_base_dir)
    
    tables_dir = os.path.join(output_base_dir, "tables")
    figures_dir = os.path.join(output_base_dir, "figures")
    temp_dir = os.path.join(output_base_dir, "temp")
    
    for d in [tables_dir, figures_dir, temp_dir]:
        os.makedirs(d, exist_ok=True)
        
    print(f"\n[*] 开始处理 PDF: {pdf_path}")
    print(f"[*] 输出目录: {output_base_dir}")

    # 用于收集元数据列表
    figures_metadata = [] 
    tables_metadata = []
    full_pdf_text = "" # 用于收集全文
    
    doc = fitz.open(pdf_path)
    global_counters = {"Table": 0, "Figure": 0}

    for page_idx, page in enumerate(doc):
        # 1. 收集全文文本
        full_pdf_text += page.get_text() + "\n"
        print(f"\n--- Page {page_idx + 1} ---")
        
        # A. 检测
        elements = detect_layout_elements(page)
        
        if not elements:
            print("  (本页无图表)")
            continue

        for elem in elements:
            e_type = elem['type']
            bbox = elem['bbox']
            # === 新增：针对表格进行文本对齐校准 ===
            # Figure 不做这个操作，因为 Figure 内部可能没有文本块，会导致框缩成0
            if e_type == 'Table':
                print(f"    [校准前] BBox: {[int(x) for x in bbox]}")
                bbox = refine_bbox_with_text(page, bbox)
                print(f"    [校准后] BBox: {[int(x) for x in bbox]}")
            # ==================================
            
            # B. 匹配 ID
            elem_id, caption = find_caption_and_id(page, bbox, e_type)
            
            # 自增 ID 兜底
            if elem_id == "unknown":
                global_counters[e_type] += 1
                elem_id = f"auto_p{page_idx+1}_{global_counters[e_type]}"
            
            print(f"  > 发现 {e_type} | ID: {elem_id} | Caption长度: {len(caption)}")
            
           # C. 裁剪图片
            rect = fitz.Rect(bbox)
            rect.x0 -= 5; rect.y0 -= 5; rect.x1 += 5; rect.y1 += 5
            rect &= page.rect 
            zoom = 3.0 
            mat = fitz.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=mat, clip=rect)
            
            # --- 分支处理 ---
            
            if e_type == 'Table':
                # 裁剪图先保存到临时文件，供 VLM 读表
                temp_img_path = os.path.join(temp_dir, f"table_{elem_id}_crop.png")
                pix.save(temp_img_path)
                # [原有的] 生成 Markdown
                md_content = image_to_markdown_table(temp_img_path)
                table_summary = None
                success_csv = False

                if md_content:
                    # 1. 保存 Markdown (作为备份和人类阅读)
                    md_path = os.path.join(tables_dir, f"table_{elem_id}.md")
                    with open(md_path, "w", encoding="utf-8") as f:
                        f.write(md_content)
                    
                    # 2. [新增] 转换为 CSV (给 Agent 的 Pandas 用)
                    # 这一步实现了 "Outcome: Agent 直接读取 CSV 文件" [cite: 20]
                    csv_path = os.path.join(tables_dir, f"table_{elem_id}.csv")
                    success_csv = convert_md_to_csv(md_content, csv_path)
                    # 3. 基于 Markdown 生成一句话摘要，用于向量库检索
                    table_summary = summarize_table_markdown(md_content)

                if md_content and success_csv:
                    # 优先使用 VLM 生成的一句话摘要；若失败，则退回到简单的基于 caption 的描述
                    if table_summary:
                        desc = table_summary
                    else:
                        # 简单兜底：表 ID + 截断后的 caption
                        short_cap = (caption or "").strip().replace("\n", " ")
                        if len(short_cap) > 80:
                            short_cap = short_cap[:77] + "..."
                        desc = f"Table {elem_id}: {short_cap}" if short_cap else f"Table {elem_id}"

                    # 记录 metadata（description 将进入向量库）
                    tables_metadata.append({
                        "id": elem_id,
                        "description": desc,
                        "file_path": csv_path  # 记下 CSV 的路径
                    })

            elif e_type == 'Figure':
                # 先保存裁剪图到 figures 目录，再用于 VLM 提取图表数据
                final_img_path = os.path.join(figures_dir, f"fig_{elem_id}.png")
                pix.save(final_img_path)
                # --- 任务 A: 生成语义描述 (Description) -> 存为 .txt ---
                # 这是为了让 Agent 能“搜到”这张图
                print(f"    正在生成语义描述...")
                desc_content = image_to_caption_desc(final_img_path) # 记得保留这个函数调用
                
                if desc_content:
                    # 记录 metadata
                    figures_metadata.append({
                        "id": elem_id,
                        "description": desc_content, # VLM 生成的详细描述
                        # 这里选择图片本身作为物理文件路径，便于检索后直接打开图像
                        "file_path": final_img_path
                    })

                # --- 任务 B: 提取结构化数据 (Data) -> 存为 .json 和 .csv ---
                # 这是为了让 Agent 能“计算”这张图
                print(f"    正在提取图表数据 (JSON Mode)...")
                chart_json = image_to_chart_data(final_img_path)
                
                if chart_json:
                    # 去掉可能的 ```json 包裹，再写入，保证 .json 文件是合法 JSON
                    cleaned_json = strip_markdown_json(chart_json)
                    json_path = os.path.join(figures_dir, f"fig_{elem_id}_data.json")
                    with open(json_path, "w", encoding="utf-8") as f:
                        f.write(cleaned_json)
                    # 转换为 CSVs
                    saved_csvs = save_json_to_csvs(cleaned_json, figures_dir, elem_id)
                    if saved_csvs:
                        print(f"    [√] 已生成 {len(saved_csvs)} 个子图数据文件: {saved_csvs}")
    # 清理临时文件夹
    shutil.rmtree(temp_dir)
    # --- 循环结束后，调用向量库存储 ---
    vector_db_path = os.path.join(output_base_dir, "chroma_db")
    save_to_vector_db(full_pdf_text, figures_metadata, tables_metadata, vector_db_path)
    
    print("\n[*] 处理完成！所有结果已保存。")

# ==========================================
# 5. 运行入口
# ==========================================

if __name__ == "__main__":
    # 请确保同目录下有一个名为 sample.pdf 的文件，或者修改下面的路径
    pdf_path = "sample.pdf"
    
    # 结果输出位置
    workspace_path = "./workspace/papers/paper_001"
    
    if os.path.exists(pdf_path):
        ingest_paper(pdf_path, workspace_path)
    else:
        print(f"[!] 未找到文件: {pdf_path}")
        print("请将你要处理的论文重命名为 sample.pdf 放在此目录下，或修改代码中的 pdf_path 路径。")