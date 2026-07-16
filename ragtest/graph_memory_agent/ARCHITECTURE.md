# 架构设计

## 1. 总体架构

```mermaid
flowchart LR
    U["用户问题 + 回答模式"] --> O["Agent Orchestrator"]
    O --> K["GraphRAG 知识召回\nParquet + LanceDB"]
    O -->|仅记忆增强模式| M["Mem0 记忆召回\n语义 + 全文 + 实体信号"]
    K --> F["证据融合与充分性判断"]
    M --> F
    F --> L["DeepSeek 单次结构化生成"]
    L --> A["回答 + 引用 + 知识状态"]
    L --> W["Memory Writer"]
    W --> N["Mem0 neo4j_graph provider\nAgent* 记忆子图"]
    N -.只读关联.-> G["Neo4j GraphRAGEntity"]
```

系统分成两个边界清晰的数据层：

- **知识层**：当前 GraphRAG 索引及导入 Neo4j 的知识图谱，只读。
- **图记忆层**：会话、问题、用户陈述、Agent 回答、候选实体、待验证主张和反馈，可写。

GraphRAG 仍然通过 Parquet + LanceDB 工作。Neo4j 中的知识图谱主要用于图遍历、记忆关联和可视化，不取代当前 GraphRAG 检索链路。

回答模式定义了每轮的读取边界：

- `strict_knowledge`：不读取最近会话或 Mem0，只把当前问题交给 GraphRAG；无直接证据时明确回答不知道或没有相关信息。
- `memory_augmented`：同时读取当前会话、跨对话 Mem0 记忆和 GraphRAG；个人信息与对话历史可由用户原话支持，医疗事实仍必须由 GraphRAG 支持。

两种模式都会保存本轮记录。保存不改变当前轮的读取边界，只让以后选择记忆增强模式时可以召回。

Mem0 是当前记忆生命周期的统一入口：Agent 通过 `Memory.search()` 召回，通过
`Memory.add(..., infer=False)` 写入，并通过 `delete/reset` 维护生命周期。自定义
`neo4j_graph` provider 实现 Mem0 的 `VectorStoreBase`，所以向量、文本和元数据仍然
落在 Neo4j 的 `AgentMemory`/`AgentMemoryEntity` 节点，而不是 Qdrant。会话、证据、
未解决问题以及到 `GraphRAGEntity` 的关系仍由 `MemoryRepository` 管理。

## 2. 单轮问答流程

```mermaid
sequenceDiagram
    participant User as 用户
    participant Agent as Agent
    participant Memory as Neo4j 图记忆
    participant RAG as GraphRAG
    participant LLM as DeepSeek

    User->>Agent: message + mode
    opt memory_augmented
        Agent->>Memory: Mem0 search + 最近会话
        Memory-->>Agent: episodic / semantic memory
    end
    Agent->>RAG: 本地知识召回
    RAG-->>Agent: entities / relationships / sources
    Agent->>LLM: 问题 + 融合证据 + 输出 JSON 约束
    LLM-->>Agent: answer + status + memory_candidates
    Agent->>Memory: Mem0 add + turn/question/evidence links
    Agent-->>User: answer + citations + memory action
```

### 2.1 输入处理

- 记录用户消息为 `AgentTurn`。
- 用 bge-m3 生成 1024 维查询向量。
- 进行轻量实体识别和实体链接：
  - 优先匹配 `GraphRAGEntity.title`；
  - 其次匹配已有 `AgentMemoryEntity.canonical_name`；
  - 无匹配时创建候选记忆实体，状态为 `candidate`。

### 2.2 图记忆召回

并行召回：

1. 当前会话最近若干轮；
2. Neo4j 向量索引中相似的 `AgentMemoryItem`；
3. 命中实体周围 1~2 跳的主张、问题和历史回答；
4. 同一用户未解决且主题相近的问题；
5. 用户明确表达的偏好、纠错和约束。

召回结果必须按 `user_id` 隔离。共享医疗知识与个人记忆不能混在同一个访问范围中。

### 2.3 GraphRAG 知识召回

第一版复用当前 local search 的 context builder，单独获取：

- entities
- relationships
- community reports
- sources/text units

目标是只执行召回，不先生成答案。融合完成后统一调用一次 DeepSeek，避免“GraphRAG 生成一次 + Agent 再生成一次”的重复费用。

如果第一阶段直接复用 `api.local_search()`，可以先接受两段式实现；第二阶段再下沉到 context builder，收敛为一次生成调用。

### 2.4 证据充分性

不建立人工知识边界清单，而是在每次检索后动态判断：

- `supported`：存在能直接支持答案的原文或图关系；
- `partial`：只有部分问题能被证据支持；
- `unsupported`：没有足够证据回答；
- `conflicted`：记忆或知识证据互相矛盾。

判断依据包含实际进入上下文的来源数、实体/关系命中、证据覆盖问题子项的比例和矛盾检测。LLM 可以参与分类，但最终写入前必须经过确定性规则校验。

### 2.5 一次结构化生成

DeepSeek 输出经过 Pydantic 校验的 JSON Object：

```json
{
  "answer": "面向用户的回答",
  "knowledge_status": "supported",
  "citations": [
    {"source_type": "text_unit", "source_id": "...", "claim": "..."}
  ],
  "memory_candidates": [
    {
      "kind": "question",
      "subject": "...",
      "predicate": "...",
      "object": "...",
      "status": "unresolved",
      "confidence": 0.0
    }
  ],
  "follow_up": null
}
```

继续使用项目已经适配的 DeepSeek `json_object` 模式，并保留 Pydantic 事后校验。

## 3. 检索不到时如何写记忆

检索不到不触发“自动创造新知识”，而执行以下动作：

1. 将问题写为 `AgentQuestion(status=unresolved)`；
2. 写入问题向量、关键词和提及实体；
3. 将候选实体标记为 `candidate`；
4. 如果问题包含隐含断言，将其写成 `AgentClaim(status=hypothesis)`，而不是事实关系；
5. 保存 Agent 当时的“不足以回答”响应；
6. 以后用户补充信息、GraphRAG 更新或接入可靠外部来源时，再把问题标为 `resolved`。

例如用户问“药物 X 是否能治疗疾病 Y”，不能因为句子中出现两个实体就写入 `X-TREATS-Y`。只能写：

```text
(Question)-[:MENTIONS]->(X)
(Question)-[:MENTIONS]->(Y)
(HypothesisClaim {status: "unverified"})
```

## 4. 记忆类型

### Episodic memory

记录发生过什么：会话、轮次、问题、回答、反馈、时间顺序。

### Semantic memory

记录可复用的信息：用户确认的事实、实体别名、偏好、已解决问题、带来源的主张。

### Working memory

本轮与最近若干轮拼接出的临时上下文，不需要全部永久写入；只保留有用摘要和引用。

### Unresolved memory

记录当前知识不足的问题、候选实体和假设，作为以后补全知识的入口。

## 5. 记忆写入政策

| 信息来源 | 初始状态 | 建议置信度 | 是否可直接作为医疗事实 |
|---|---|---:|---|
| GraphRAG 原文证据 | verified | 0.85 | 可以，必须带来源 |
| 多条一致 GraphRAG 证据 | verified | 0.90~0.98 | 可以 |
| 用户明确提供 | user_provided | 0.55 | 不可以，除非仅作为用户偏好/个人陈述 |
| LLM 从问题推断 | hypothesis | 0.20 | 不可以 |
| 无证据的 Agent 回答 | rejected_write | 0.00 | 禁止写入事实层 |
| 用户纠错 | corrected | 继承并降级旧主张 | 需要保留纠错链 |

医疗事实不会仅因重复出现而自动升级为 `verified`。重复只增加 `mention_count`，不会替代可靠证据。

## 6. API 设计

### `POST /v1/chat`

请求：

```json
{
  "user_id": "local-user",
  "conversation_id": "optional-existing-id",
  "message": "百日咳通过什么方式传播？",
  "mode": "memory_augmented"
}
```

响应：

```json
{
  "conversation_id": "...",
  "turn_id": "...",
  "answer": "...",
  "answer_mode": "memory_augmented",
  "knowledge_status": "supported",
  "evidence": [],
  "memory": {
    "recalled_ids": [],
    "written_ids": [],
    "unresolved_question_id": null
  }
}
```

计划中的管理接口：

- `GET /v1/conversations/{id}`
- `GET /v1/memory/search?q=...`
- `POST /v1/feedback`
- `DELETE /v1/memory/{id}`
- `DELETE /v1/users/{user_id}/memory`
- `GET /v1/graph/subgraph?conversation_id=...`

## 7. 技术选型

- Agent API：FastAPI
- 编排：原生 Python 服务层，第一版不引入重量级 Agent 框架
- 生成模型：当前 DeepSeek completion 配置
- Embedding：本地 Ollama bge-m3，1024 维
- 知识召回：GraphRAG context builder / local search
- 图记忆：Neo4j Python Driver
- Schema 校验：Pydantic
- CLI：用于最早期端到端验证
- UI：API 稳定后再选择 Gradio 或独立 Web UI

## 8. 隔离与安全

- 所有 Agent 节点必须带 `namespace=medical-agent-v1`。
- 个人记忆必须带 `user_id`。
- Agent 不具有修改 `GraphRAGEntity` 的代码路径。
- Neo4j 密码仅从环境变量读取。
- 日志不记录密码、完整医疗隐私信息或模型密钥。
- 支持用户记忆导出、删除和纠错。
- 回答属于知识辅助，不替代诊断；紧急医疗问题应提示及时就医。

## 9. 可视化目标

Neo4j/GraphXR 中可以分别观察：

- 用户 → 会话 → 轮次时间线；
- 问题 → 提及实体 → GraphRAG 知识实体；
- 未解决问题聚类；
- Claim 的 verified/hypothesis/conflicted 状态；
- 哪些证据支持了哪次回答；
- 用户纠错如何改变后续记忆。
