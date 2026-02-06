---
name: Table Analyst 拿到 CSV 的修改方案
overview: Table Analyst 拿不到 CSV 的原因有二：一是 LLM 从未收到 file_env 中的路径；二是若用 Docker 执行代码，宿主路径在容器内不存在。本方案通过注入 file_env 到节点输入并（可选）在送进 Docker 前做路径替换，保证科研 Agent 能稳定读写表格。
todos: []
isProject: false
---

# Table Analyst 拿不到 CSV：原因与修改方案

## 问题根因

1. **file_env 未传入 Table Analyst 的 LLM**
  [main.py](src/main.py) 在第一轮把 `file_env` 放进 state，checkpoint 会持久化。但 [create_react_agent](src/nodes.py) 的默认行为是：只把 `state["messages"]` 和静态 `prompt` 拼在一起送给模型，**不会**把 `state["file_env"]` 写进任何一条消息。  
   因此 prompt 里虽写「文件路径通常在 file_env 中」，模型实际**从未看到** `file_env` 的内容，只能根据用户那句「table 1, table 2」瞎猜路径，结果就是「无法找到 CSV」。
2. **Docker 内路径与宿主不一致**（若使用 Docker 执行 Pandas）
  [tools.py](src/tools.py) 里 `execute_pandas_code` 把宿主的 `./workspace/papers` 挂到容器里的 `/workspace`。  
   `file_env` 里存的是宿主路径（如 `./workspace/papers/paper_001/tables/table_1.csv`）。即使将来模型拿到了这些路径并生成 `pd.read_csv("...")`，这段代码在**容器内**执行时，宿主路径不存在，会报 File not found。  
   因此需要：要么让模型在「写代码」时使用容器路径（如 `/workspace/paper_001/tables/table_1.csv`），要么在把代码交给 Docker 前做一次路径替换。

---

## 修改建议

### 1. 在 Table 节点把 file_env 注入给 LLM（必做）

**位置**：[src/nodes.py](src/nodes.py) 的 `table_node`。

**做法**：在调用 `table_agent_executor.invoke(state)` 之前，用当前 `state["file_env"]` 拼一条**仅在本节点内使用的**系统消息，并把它插到本次调用用的 `messages` 最前面，再传入 executor；不要改全局 state 里持久化的 messages，避免污染多轮对话。

- 从 `state.get("file_env", {})` 取出当前 file_env，格式化成可读字符串（例如 `json.dumps(..., indent=2, ensure_ascii=False)` 或 `"语义名 -> 路径"` 一行一条）。
- 构造一条 `SystemMessage(content="【当前可用文件路径】\n" + 上述字符串)`。
- 构造本次调用的 state：`augmented = {**state, "messages": [该系统消息] + list(state["messages"])}`。
- 调用 `table_agent_executor.invoke(augmented)`，用其返回的 `result` 照常取 `last_message` 和写 scratchpad。

这样 Table Analyst 的模型每次都能看到「当前有哪些表/图、路径是什么」，才能稳定调用 `read_csv_head(path)` 和生成正确的 `execute_pandas_code`。

**可选**：若希望 Text Analyst 也看到 file_env（例如在检索后结合「有哪些表」做总结），可用同样方式在 `text_node` 里对 `state["messages"]` 前插一条仅含 file_env 的 SystemMessage 再 invoke。

---

### 2. 在送入 Docker 前对代码做路径替换（在用 Docker 时必做）

**位置**：[src/tools.py](src/tools.py) 的 `execute_pandas_code`，在把 `code` 写入临时 snippet 文件、并启动 Docker 之前。

**做法**：对字符串 `code` 做一次路径替换，把「宿主上的 workspace/papers 路径」统一成「容器内路径 `/workspace/`」，再写文件、再 `docker run`。

- 在工具内计算宿主 workspace 的绝对路径，例如 `workspace_papers = os.path.abspath("./workspace/papers")`（与当前挂载逻辑一致）。
- 对 `code` 做替换（注意顺序和边界，避免误替换）：
  - 将 `workspace_papers` 的字符串形式（含末尾有无 `/`）替换为 `"/workspace/"`；
  - 将 `"./workspace/papers/"` 或 `"workspace/papers/"` 替换为 `"/workspace/"`（避免相对路径在容器内无效）。
- 用替换后的字符串写入 snippet，再执行 Docker。  
这样模型生成的代码里即使用的是宿主路径，在容器里也会变成 `/workspace/paper_001/...`，能正确读到 CSV。

**注意**：`read_csv_head` 仍在**宿主**执行，继续用 `file_env` 里的宿主路径即可，无需改。

---

### 3. 与前端/多用户的兼容

- **file_env 来源**：当前由 [main.py](src/main.py) 的 `build_file_env(WORKSPACE_DIR)` 在启动时扫一次目录得到；多轮对话依赖 checkpoint 中的 state 保留该 `file_env`。  
将来接前端时，只要「每个会话 / 每个 thread_id 的首次请求」里把该会话对应的 workspace 的 file_env 写入 state（或等价地注入一条带 file_env 的消息），Table/Text 节点用同样方式注入到当次调用即可，无需改节点接口。
- **路径约定**：建议在文档或配置里约定「workspace 在宿主上的根目录」与「容器内挂载为 `/workspace`」的对应关系，便于后续扩展多论文/多 workspace。

---

## 小结


| 问题                         | 处理                                                                                    |
| -------------------------- | ------------------------------------------------------------------------------------- |
| Table Analyst 看不到 file_env | 在 `table_node` 中把 `state["file_env"]` 格式化成一条 SystemMessage，拼到本次 invoke 的 messages 前面。 |
| Docker 内路径不对               | 在 `execute_pandas_code` 写 snippet 前，把 code 里的宿主 workspace 路径替换为 `/workspace/`。        |
| 前端/多用户                     | 保持「每会话 state 含 file_env」的约定，首次请求写入；节点逻辑无需改。                                           |


按上述修改后，用户问「table 1, table 2 展示的实验结果怎么样」时，Table Analyst 会拿到具体 CSV 路径并正常读表、计算，Lead Scientist 才能基于真实数据写报告，适合作为科研 Agent 的长期行为。