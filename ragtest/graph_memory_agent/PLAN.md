# 实施计划

## 阶段 0：冻结基线

目标：确保新 Agent 不影响当前已验证的 GraphRAG。

工作：

- 记录现有 local query 的基线问题、回答、证据和耗时；
- 记录 Neo4j `medical-pilot` 的 2715 个实体和 3220 条关系；
- 为 Agent 使用独立 `namespace=medical-agent-v1`；
- 新代码仅放在 `ragtest/graph_memory_agent/`。

验收：

- 现有 `graphrag query` 输出保持可用；
- Agent schema 不修改或删除 `GraphRAGEntity`。

## 阶段 1：Neo4j Memory Repository

目标：先完成不依赖 LLM 的可靠图记忆读写。

工作：

- 实现 schema 初始化命令；
- 实现 User、Conversation、Turn、Question、Claim、Evidence CRUD；
- 实现事务批量写入和幂等 `MERGE`；
- 实现按 user/conversation 删除与导出；
- 实现实体链接到 `GraphRAGEntity`；
- 实现单元测试和临时 Neo4j 测试数据集。

验收：

- 重复写入不会生成重复节点；
- 不同用户不能召回对方的个人记忆；
- 进程重启后仍能恢复会话；
- Neo4j Browser 能看到完整会话图。

## 阶段 2：混合记忆召回

目标：实现图遍历、向量和时间上下文的混合召回。

工作：

- 用 bge-m3 为 MemoryItem 生成 1024 维 embedding；
- 创建 Neo4j vector/full-text index；
- 实现相似记忆 top-k；
- 实现命中实体 1~2 跳图遍历；
- 实现最近轮次和未解决问题召回；
- 记录每次召回的分数和原因。

验收：

- “它有哪些常用药？”能关联上一轮疾病实体；
- 进程重启后追问仍能召回；
- 召回结果带来源、状态和置信度。

## 阶段 3：GraphRAG Retrieval Adapter

目标：把当前 GraphRAG 证据作为只读知识上下文接入 Agent。

工作：

- 封装现有表加载与 local context builder；
- 返回统一 Evidence DTO；
- 保留 entities/relationships/sources 的原始 ID；
- 实现 `supported/partial/unsupported/conflicted` 判断；
- 第一版允许复用 `api.local_search()`，之后下沉到纯召回。

验收：

- 已知问题能返回 GraphRAG 原文引用；
- 不支持的问题不会生成伪引用；
- 不需要维护手工知识边界列表。

## 阶段 4：Agent Orchestrator

目标：完成一轮问答和记忆写入闭环。

工作：

- 融合知识证据、图记忆和最近会话；
- 定义 Pydantic 结构化输出；
- 接入 DeepSeek JSON Object；
- 实现写入政策和禁止项；
- 实现回答、引用和 memory action 输出；
- 目标收敛为每轮一次 DeepSeek completion。

验收场景：

1. **已知问题**：百日咳传播方式 → 有证据回答；
2. **未知问题**：索引外疾病 → 明确不足并创建 unresolved question；
3. **追问记忆**：“它有哪些药？” → 记住上一轮实体；
4. **用户补充**：保存为 user_provided，不自动当成医疗事实；
5. **用户纠错**：旧主张保留并建立 CORRECTS 关系；
6. **重复问题**：ask_count 增加，不重复创建问题节点。

## 阶段 5：CLI、API 与可视化

目标：提供稳定可用的交互面。

工作：

- CLI：最快完成端到端调试；
- FastAPI：实现 `/v1/chat`、memory search、feedback、delete；
- 增加健康检查和结构化日志；
- 提供 Neo4j Browser/GraphXR 查询模板；
- API 稳定后再加入 Gradio 或独立前端。

验收：

- 问答、证据和记忆动作可同时返回；
- 能从可视化界面定位一次回答使用了哪些证据；
- 删除会话后对应个人记忆消失，不影响知识图谱。

## 阶段 6：评估与加固

目标：在扩大数据或增加用户前验证可靠性。

评估维度：

- 有证据回答准确率；
- 无证据时的拒答/澄清率；
- 伪事实写入率，目标为 0；
- 跨会话记忆召回准确率；
- 引用可追溯率；
- 平均 DeepSeek 调用数与 Token；
- p50/p95 延迟；
- 用户隔离与删除正确性。

## 推荐的下一次开发范围

下一阶段只实现“阶段 1 + 阶段 2 的最小闭环”：

1. `models.py`：Pydantic DTO；
2. `memory_repository.py`：Neo4j schema/CRUD；
3. `embedding.py`：复用 Ollama bge-m3；
4. `memory_retriever.py`：recent + vector + graph；
5. `cli_memory_demo.py`：写入两轮对话，重启后召回；
6. `tests/`：幂等、隔离、纠错和删除测试。

完成后再接 GraphRAG 和 DeepSeek，可以先把最容易出错的记忆层单独验证清楚。
