---
name: ""
overview: ""
todos: []
isProject: false
---

# Supervisor 计划与失败反馈方案（修改版）

## 一、你的两点修改

1. **Supervisor 的 plan 显式地只给 Supervisor 自己看**：不写入 scratchpad，避免污染证据链、也不让 Lead Scientist 看到。用**独立 state 字段**存计划，仅供 Supervisor 读写与调试打印。
2. **专家失败如何返回给 Supervisor**：希望逻辑简单、但能起到解决错误的作用；并明确 Supervisor 能否担起「根据失败做决策」的角色，以及可落地的例子。

---

## 二、Supervisor 计划：仅自己可见

- 在 [state.py](src/state.py) 中新增字段，例如：
  - `supervisor_plan: str`
  - 含义：当前轮 Supervisor 的「计划/理由」，仅用于 Supervisor 自身下一轮可读（若需要）和**调试输出**；不参与 Lead Scientist 的 evidence。
- 在 [nodes.py](src/nodes.py) 的 `supervisor_node` 中：
  - 让 LLM 按固定格式输出两段：`【计划】...` 与 `【下一步】节点名`。
  - 解析后：将「计划」写入 **state 的 supervisor_plan**（覆盖即可），将「下一步」映射为 `next_step`。
  - **不再**把计划写入 scratchpad；若之前有「决定」写 scratchpad 的调试用逻辑，可改为只写 `next_step` 或保留一句简短 `[Supervisor] 下一步: Table_Analyst` 便于流式调试，计划正文只在 `supervisor_plan` 里。
- 在 [main.py](src/main.py) 的调试循环中：
  - 当 `node_name == "Supervisor"` 且该步 update 中有 `supervisor_plan` 时，打印该字段（例如 `print(update.get("supervisor_plan", ""))`），这样你在控制台能看到「只给 Supervisor 看的计划」，而 Lead Scientist 不会在 scratchpad 里看到这段。

这样「计划」与「证据链」彻底分离，逻辑简单。

---

## 三、专家失败如何返回：简单且可纠错

目标：**逻辑尽量简单，但让 Supervisor 有明确信号去做「补救决策」**。

### 3.1 推荐形式：单一「上一轮失败」槽位

- 在 [state.py](src/state.py) 增加一个**可选**字段（每轮至多一条「最近一次失败」即可）：
  - `last_failure: dict`（或 `Optional[dict]`）
  - 结构建议：`{"node": "Table_Analyst", "message": "执行错误: ..."}`  
  若希望再简单一点区分类型，可加一个键：`"type": "ExecutionError"` 或 `"FileNotFound"`（字符串即可，不做复杂枚举）。
- **语义**：表示「上一轮被调用的专家是否失败」；由**专家节点在失败时写入**，成功则不写（或写空/不更新）。  
  - 实现上可以：专家成功时返回 `{}` 或不返回 `last_failure`；失败时返回 `{"node": "Table_Analyst", "message": "...", "type": "ExecutionError"}`。  
  - 若 state 的 reducer 是「覆盖」（即 `last_failure` 不用 `operator.add`），则自然只保留「最近一次失败」，逻辑最简单。

这样 Supervisor 每次被调用时能看到：**有没有 last_failure、是哪个 node、大概什么原因（message/type）**，再结合 scratchpad 的详细文字做决策即可。

### 3.2 Supervisor 能否起到解决错误的作用？

可以。Supervisor 的职责就是「根据当前状态（含 scratchpad + last_failure）做路由」；把「根据失败制定补救计划」放进它的**计划**里，再在**下一步**里选节点，就能起到纠错作用，且不必在图里加额外节点或复杂状态机。

### 3.3 可落地的例子（逻辑简单）

- **例 1：Table_Analyst 执行失败（路径或 Docker 报错）**
  - 专家返回：`last_failure = {"node": "Table_Analyst", "message": "execute_pandas_code 执行超时/报错", "type": "ExecutionError"}`，同时 scratchpad 照常写人类可读的失败说明。
  - Supervisor 看到 `last_failure.node == "Table_Analyst"` 且 type 为执行类错误。在 **supervisor_plan** 里写（仅自己看）：「Table 专家上次执行失败，本次计划：再派 Table 一次，让其先用 read_csv_head 确认路径再写代码执行。」
  - **下一步**：仍选 `Table_Analyst`。Table 节点本身已有 prompt 要求「先用 read_csv_head 再 execute_pandas_code」，重试时模型往往会更注意路径，无需在 state 里再传「任务提示」。
- **例 2：Visual_Analyst 未找到图**
  - 专家返回：`last_failure = {"node": "Visual_Analyst", "message": "未找到图片文件", "type": "NoImageFound"}`。
  - Supervisor 计划：「Visual 未找到图，可能 file_env 中无对应 Figure；改派 Text 专家检索论文中图表描述，或直接交给 Lead_Scientist 说明图表证据不足。」
  - **下一步**：选 `Text_Analyst` 或 `Lead_Scientist`，实现「换专家」或「收尾并说明限制」。
- **例 3：同一专家已失败过一次（从 scratchpad 可见）**
  - Supervisor 计划：「scratchpad 显示 Table 已失败一次，再派一次若仍无进展则交给 Lead_Scientist 说明表格数据未能获取。」
  - **下一步**：再选一次 `Table_Analyst`；若后续再次失败，下一轮 Supervisor 可决定 `Lead_Scientist`，在报告中声明数据未拿到。  
  （若不想在 state 里维护「失败次数」，仅靠 scratchpad 里出现两次同一专家的失败描述即可判断，逻辑保持简单。）

以上都不需要「重试计数器」或复杂状态机，只要：**last_failure 提供明确信号 + Supervisor 在 plan 里写补救策略 + next_step 选节点**。

---

## 四、实现要点小结


| 项目            | 做法                                                                                     |
| ------------- | -------------------------------------------------------------------------------------- |
| Supervisor 计划 | 仅写入 state 的 `supervisor_plan`，不写 scratchpad；调试时在 main 里对 Supervisor 的 update 打印该字段。    |
| 失败反馈          | state 增加 `last_failure: dict`（如 `node`, `message`, 可选 `type`）；专家失败时写入，成功不写；reducer 覆盖。 |
| Supervisor 纠错 | 在 system prompt 中要求：若 `last_failure` 非空，须在【计划】中先写如何应对（重试/换专家/交 Lead 说明不足），再输出【下一步】。    |


这样既满足「计划只给 Supervisor 看」，又用「last_failure + 计划 + 路由」在逻辑简单的前提下让 Supervisor 起到解决错误的作用；上面三个例子可直接作为 prompt 示例或文档说明写进项目。