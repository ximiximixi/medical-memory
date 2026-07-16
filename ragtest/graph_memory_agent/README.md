# Graph Memory QA Agent

这是一个基于当前医疗 GraphRAG 项目的可运行问答 Agent。目标是：

- 支持“严格知识”和“记忆增强”两种显式回答模式；
- 严格知识模式只使用当前 GraphRAG 索引检索到的知识；
- 记忆增强模式还可使用用户明确提供的信息和历史对话；
- 不预先维护或人工盘点知识边界；
- 检索证据不足时，把问题及其相关上下文写入图记忆；
- Agent 的会话记忆、实体记忆、主张和待解决问题均存入 Neo4j；
- 记忆可在 Neo4j/GraphXR 中直接观察和分析；
- 不修改现有 GraphRAG 的 Parquet、LanceDB、缓存或查询配置。

## 核心原则

1. **知识层只读**：`GraphRAGEntity` 和 `GRAPHRAG_RELATIONSHIP` 是现有知识图谱，Agent 不修改。
2. **记忆层可写**：所有新记忆使用 `Agent*` 标签，并带 `namespace`、`user_id` 和来源信息。
3. **未知不等于事实**：检索不到时保存 `AgentQuestion(status=unresolved)`，不会把模型猜测写成医疗事实。
4. **每条记忆可追溯**：主张必须能回溯到用户消息、GraphRAG 证据或以后接入的外部来源。
5. **一次生成调用优先**：目标是每轮一次 DeepSeek 生成，加一次本地 bge-m3 查询向量。
6. **可删除、可纠错**：用户记忆可以按用户、会话或单条主张删除和标记为错误。
7. **模式边界明确**：严格知识模式不读取当前会话历史或 Mem0；记忆增强模式才召回二者。

## 目录内容

- [ARCHITECTURE.md](ARCHITECTURE.md)：总体架构、检索与记忆写入流程。
- [MEMORY_MODEL.md](MEMORY_MODEL.md)：节点、关系、状态和置信度规则。
- [schema.cypher](schema.cypher)：计划使用的 Neo4j 约束与索引；目前仅为设计，不会自动执行。
- [config.example.yaml](config.example.yaml)：Agent 建议配置。
- [PLAN.md](PLAN.md)：分阶段实施计划和验收标准。
- `app.py`：FastAPI 接口和前端入口。
- `agent.py`：共享记忆、GraphRAG 检索和写回编排。
- `mem0_memory.py`：Mem0 `Memory` API 适配和医疗安全写入策略。
- `memory_repository.py`：会话、证据及隔离的 `Agent*` Neo4j 图读写。
- `mem0-main/`：当前项目使用的 Mem0 源码；包含自定义 `neo4j_graph` provider。
- `static/`：对话、证据、记忆重置和图可视化前端。

## 当前可用功能

- 一个 `AgentUser` 同时拥有多个 `AgentConversation`；
- 每轮可切换严格知识/记忆增强模式，默认使用记忆增强；
- 当前会话保留独立聊天记录；
- Mem0 统一管理记忆的 add/search/get/update/delete 生命周期；
- Mem0 的 `neo4j_graph` provider 把向量和元数据直接保存为 `AgentMemory` 图节点；
- `AgentMemoryEntity-[:LINKED_TO]->AgentMemory` 保留可遍历的图记忆结构；
- Mem0 混合检索跨所有对话召回相关问答；
- 每轮只进行一次 DeepSeek GraphRAG 回答调用；
- 回答展示实际入模的实体、关系、来源和社区证据；
- 证据不足时创建 `AgentQuestion(status=unresolved)`；
- 原生 Canvas 可视化会话、记忆、证据和关联知识实体；
- 可删除单个对话，或重置全部 Agent 记忆；两者都不会删除 GraphRAG 图。

## 本地启动

从仓库根目录执行：

```bash
.venv/bin/python ragtest/graph_memory_agent/run.py
```

按提示输入 Neo4j 密码，然后访问：

```text
http://127.0.0.1:8765
```

如需重新安装 Web 依赖：

```bash
uv pip install --python .venv/bin/python \
  -r ragtest/graph_memory_agent/requirements.txt \
  -e ragtest/graph_memory_agent/mem0-main
```

页面右上角的“回答模式”选择器可随时切换模式，选择结果保存在浏览器本地。
无论以哪种模式回答，本轮都会写入图记忆，供以后在记忆增强模式中使用；严格知识
模式在回答前不会读取这些记忆。

启动时会幂等创建 Agent 专属约束、全文索引和 1024 维向量索引。Mem0
默认以 `infer=False` 保存完整问答，因此不会增加第二次 LLM 调用，也不会把模型从
医疗问句中推断的内容自动提升为事实。Mem0 的本地历史数据库写在
`ragtest/cache/mem0/history.db`。

启动器会在 Uvicorn 启动前验证 Neo4j 凭据；交互输入错误时可重试三次，避免应用
进入 lifespan 后才以完整堆栈退出。也可以通过未纳入版本控制的环境变量或 `.env`
提供 `NEO4J_URI`、`NEO4J_USER`、`NEO4J_PASSWORD` 和 `NEO4J_DATABASE`。

## 与现有项目的关系

```text
ragtest/
├── output/                 # 现有 GraphRAG Parquet，只读
├── output/lancedb/         # 现有向量索引，只读
├── settings.yaml           # 现有模型与查询配置，只读复用
├── neo4j/                  # GraphRAG → Neo4j 导入工具
└── graph_memory_agent/     # 新 Agent，独立开发
```

当前实现不会启动全量索引，也不会改变现有 GraphRAG 问答链路。Agent 已在当前 50 条试跑数据上完成闭环验证。
