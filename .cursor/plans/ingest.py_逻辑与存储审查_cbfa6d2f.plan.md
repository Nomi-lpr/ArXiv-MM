---
name: ingest.py 逻辑与存储审查
overview: 审查 ingest.py 的向量库写入逻辑、PDF 文本与 metadata 正确性，以及图片/CSV 的存储位置；指出一处会导致运行错误的 bug 和若干可改进点。
todos: []
isProject: false
---

# ingest.py 逻辑与存储审查

## 1. 存储位置总览

所有输出均相对于 `output_base_dir`（例如 `./workspace/papers/paper_001`）：


| 类型         | 目录                           | 文件示例                                                     |
| ---------- | ---------------------------- | -------------------------------------------------------- |
| 表格         | `output_base_dir/tables/`    | `table_1.md`, `table_1.csv`                              |
| 图片与图表数据    | `output_base_dir/figures/`   | `fig_1.png`, `fig_1_data.json`, `fig_1_Subtitle_A.csv` 等 |
| 临时文件（用后删除） | `output_base_dir/temp/`      | `table_*_crop.png`（循环结束后 `shutil.rmtree(temp_dir)` 删除）   |
| 向量库        | `output_base_dir/chroma_db/` | Chroma 持久化目录                                             |


- **表格**：每张表存一份 `.md`（备份/可读）和一份 `.csv`（给 Agent/Pandas 用），路径在 [ingest.py](ingest.py) 第 552、558 行。
- **图片**：每张 Figure 存一份 `fig_{id}.png`；若 VLM 返回图表数据，再存 `fig_{id}_data.json` 和若干 `fig_{id}_{子图标题}.csv`（由 [save_json_to_csvs](ingest.py) 生成，约 456–458 行）。

---

## 2. 向量库写入逻辑（是否正确）

**PDF 正文**

- 在 [ingest_paper](ingest.py) 中，`full_pdf_text` 在每页循环开头用 `page.get_text()` 累加（约 501–502 行），再在循环结束后传给 [save_to_vector_db](ingest.py)。
- 在 `save_to_vector_db` 中按 1000 字符、200 overlap 做分块，每个 chunk 的 metadata 为 `source: "text"` 和 `chunk_id`。逻辑正确。

**Figure 元数据**

- 在 [save_to_vector_db](ingest.py) 中，每个 figure 对应一个 Document：`page_content` 为 `"Image/Figure Description: " + fig['description']`，metadata 含 `source: "figure"`、`file_path`、`fig_id`。设计合理，便于检索后按 `file_path` 打开文件。

**Table 元数据**

- 每个 table 对应一个 Document：`page_content` 为 `"Table Content Summary: " + tbl['description']`，metadata 含 `source: "table"`、`file_path`（CSV 路径）、`tbl_id`。逻辑正确。

---

## 3. 必须修复的 Bug：Figure 的 `file_path` 用了未定义的 `json_path`

**位置**：[ingest.py](ingest.py) 第 579–582 行（在 `if desc_content:` 分支内）

```python
figures_metadata.append({
    "id": elem_id,
    "description": desc_content,
    "file_path": json_path   # 错误：此时 json_path 尚未定义
})
```

**原因**：`json_path` 只在后面的 `if chart_json:` 里定义（约 593 行）。当前分支只判断了 `desc_content`，因此：

- 若本轮没有进入 `if chart_json:`（例如 VLM 未返回图表数据），这里会 **NameError: name 'json_path' is not defined**；
- 若上一轮是 Figure 且进过 `if chart_json:`，则这里用的是**上一张图**的 `json_path`，语义错误。

**建议修改**：Figure 的 `file_path` 应指向「检索到后要打开」的文件。更合理的是图片本身或固定存在的路径，例如：

- 使用 `**final_img_path**`（即 `fig_{id}.png`），这样 Agent 检索到描述后可以打开对应图片；
- 或在 Figure 分支开头就定义 `json_path = os.path.join(figures_dir, f"fig_{elem_id}_data.json")`，再在 `if desc_content:` 里用 `file_path: json_path`，但若本轮没有写入 JSON，会指向尚不存在的文件。

推荐方案：**在 `figures_metadata.append` 里将 `file_path` 改为 `final_img_path**`，保证始终指向已保存的 `fig_{id}.png`。

---

## 4. 其他逻辑与可改进点

**Table 的 description 为占位符**

- 第 564 行：`"description": f"Table {elem_id} (Contains data about ...)"` 为固定文案，检索时区分度低。
- 计划调整：为每个表格增加一次 **VLM 生成的一句话摘要**，作为向量库索引用的 `description`。具体做法是在成功得到 `md_content`（或表格截图）后，调用一个轻量的表格摘要提示词，例如“请用一句话概括该表格的核心含义和对比关系”，将返回结果写入 `tables_metadata[i]["description"]`，而不再使用固定占位字符串；必要时可以在摘要中拼接表头或 caption 关键信息，以增强可检索性。

**Figure 描述未落盘为 .txt**

- 当前仅把 `desc_content` 放进向量库，没有写入 `fig_{id}_desc.txt`。若希望与表格一样「既有向量索引又有本地文件」，可增加：在 `if desc_content:` 内写入 `figures_dir/fig_{elem_id}_desc.txt`。

**向量库每次覆盖**

- 第 113–117 行：`Chroma.from_documents(..., persist_directory=persist_dir, collection_name="paper_rag")` 每次 ingest 都会用当前 `docs` 重新创建/覆盖该 collection。接下来会改为：先使用 `Chroma(persist_directory=..., collection_name=...)` 加载/初始化向量库，如果已存在则在原 collection 上执行 `add_documents(docs)`，从而支持**多篇 PDF 累积写入同一个向量库而不覆盖历史数据**。

**无描述 / 无图表数据时的索引**

- 若某 Figure 的 `image_to_caption_desc` 失败（`desc_content` 为空），该图不会进入 `figures_metadata`，即不会被索引，但 `fig_{id}.png` 等文件仍存在。若希望「没描述也能按 id 或文件名查到」，可考虑用占位 description 或仅用 caption 仍写入一条 metadata。

---

## 5. 小结

- **存储位置**：表格在 `tables/`，图片与图表 JSON/CSV 在 `figures/`，临时裁剪在 `temp/`（会删除），向量库在 `chroma_db/`。逻辑一致。
- **向量库**：PDF 正文分块、Figure/Table 的 description + file_path 写入方式整体合理；需修复的是 **Figure 的 `file_path` 使用未定义的 `json_path**`（改为 `final_img_path`），并将 Table 的 description 改为由 VLM 生成的一句话摘要以提升检索质量。
- **进一步优化范围（本轮会落实的改动）**：1）为表格增加基于 VLM 的一句话摘要并写入 `tables_metadata.description`；2）将 Chroma 的构建从“每次覆盖”改为“加载已有 collection 后追加文档”。其它改进点（如 Figure 描述落盘为 `_desc.txt`、无描述时的降级策略）暂不处理，后续视需要再迭代。

