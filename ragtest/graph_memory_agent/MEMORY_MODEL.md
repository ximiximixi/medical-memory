# 图记忆模型

## 1. 节点

| 标签 | 用途 | 关键属性 |
|---|---|---|
| `AgentUser` | 用户记忆边界 | `key`, `user_id`, `created_at` |
| `AgentConversation` | 一次连续会话 | `key`, `conversation_id`, `summary`, `created_at` |
| `AgentTurn` | 用户或 Agent 的一轮消息 | `key`, `role`, `content`, `turn_index`, `answer_mode`, `created_at` |
| `AgentMemory` | 一轮问答形成的跨对话长期记忆 | `key`, `text`, `knowledge_status`, `embedding` |
| `AgentQuestion` | 规范化问题 | `key`, `text`, `status`, `ask_count`, `embedding` |
| `AgentMemoryEntity` | 只存在于记忆层的实体或别名 | `key`, `canonical_name`, `entity_type`, `status`, `embedding` |
| `AgentClaim` | 带主语/谓词/宾语的记忆主张 | `key`, `statement`, `status`, `confidence`, `embedding` |
| `AgentEvidence` | 引用 GraphRAG 或其他来源 | `key`, `source_type`, `source_id`, `excerpt` |
| `AgentFeedback` | 用户赞同、纠错或否定 | `key`, `kind`, `content`, `created_at` |

需要参与向量召回的节点同时增加公共标签 `AgentMemoryItem`。当前 MVP 直接召回 `AgentMemory`；`AgentQuestion` 用于跟踪未解决问题。

`AgentMemory` 和 `AgentMemoryEntity` 同时带 `Mem0MemoryItem` 标签及
`collection_name`、`payload_json`。这些字段由 Mem0 的 `neo4j_graph` provider 管理；
原有 `Agent*` 标签和关系继续作为图查询与可视化的稳定接口。旧版没有
`collection_name` 的 `AgentMemory` 会在 provider 初始化时原地补齐，不复制节点。

## 2. 与现有知识图谱的关系

现有知识图谱标签保持不变：

- `GraphRAGEntity`
- `GRAPHRAG_RELATIONSHIP`

记忆实体通过以下关系关联知识实体：

```text
(AgentMemoryEntity)-[:SAME_AS]->(GraphRAGEntity)
(AgentQuestion)-[:MENTIONS]->(GraphRAGEntity)
(AgentClaim)-[:ABOUT]->(GraphRAGEntity)
(AgentEvidence)-[:REFERENCES]->(GraphRAGEntity)
(AgentMemory)-[:MENTIONS]->(GraphRAGEntity)
```

Agent 只能创建或删除左侧的 `Agent*` 节点和关系，不能修改右侧 GraphRAG 节点的属性。

## 3. 主要关系

| 关系 | 起点 → 终点 | 含义 |
|---|---|---|
| `HAS_CONVERSATION` | User → Conversation | 用户拥有会话 |
| `OWNS` | User → Conversation | 当前 MVP 中用户拥有会话 |
| `HAS_TURN` | Conversation → Turn | 会话包含轮次 |
| `NEXT` | Turn → Turn | 时间顺序 |
| `EXPRESSES` | Turn → Question/Claim | 该轮表达的问题或主张 |
| `ANSWERS` | Agent Turn → Question | 回答了哪个问题 |
| `MENTIONS` | Question/Turn → Entity | 提及实体 |
| `SAME_AS` | MemoryEntity → GraphRAGEntity | 实体链接 |
| `SUPPORTED_BY` | Claim/Turn → Evidence | 有证据支持 |
| `CONSOLIDATED_AS` | Agent Turn → Memory | 将一轮问答固化为长期记忆 |
| `GROUNDED_IN` | Memory → Evidence | 长期记忆对应的检索证据 |
| `TRACKS` | Memory → Question | 跟踪未解决问题 |
| `CONTRADICTS` | Claim → Claim | 主张冲突 |
| `CORRECTS` | Feedback/Claim → Claim | 纠错链 |
| `RESOLVED_BY` | Question → Turn/Claim | 待解决问题被解决 |
| `DERIVED_FROM` | Claim → Turn/Evidence | 来源追踪 |
| `RELATED_TO` | MemoryItem → MemoryItem | 弱语义关联 |

## 4. 状态机

### Question

```mermaid
stateDiagram-v2
    [*] --> unresolved
    unresolved --> partial: 部分证据
    unresolved --> resolved: 获得充分证据
    partial --> resolved: 补充证据
    resolved --> reopened: 用户纠错或知识冲突
    reopened --> resolved: 重新验证
```

### Claim

```mermaid
stateDiagram-v2
    [*] --> hypothesis
    [*] --> user_provided
    hypothesis --> verified: 可靠证据
    user_provided --> verified: 可靠证据
    verified --> conflicted: 出现冲突
    hypothesis --> rejected: 被证伪
    conflicted --> corrected: 完成纠错
```

## 5. 去重键

- User：`namespace:user_id`
- Conversation：`namespace:conversation_id`
- Turn：`namespace:turn_id`
- Question：`namespace:user_id:sha256(normalized_question)`
- MemoryEntity：`namespace:user_id:normalized_name`
- Claim：`namespace:user_id:sha256(subject|predicate|object)`
- Evidence：`namespace:source_type:source_id`

所有写入使用 `MERGE`，重试不会生成重复节点。

## 6. 生命周期

- `AgentTurn` 保留原始会话记录，默认不自动删除。
- 会话结束或累计 20 轮时生成 `Conversation.summary`。
- 每次召回更新 `last_accessed_at` 和 `access_count`。
- `salience` 决定是否进入默认召回，不等于事实置信度。
- 对话相关性可以衰减；有来源的医疗事实置信度不按时间自动衰减。
- 被纠错的主张不物理删除，标记状态并保留纠错边。

## 7. 建议的默认评分

```text
recall_score =
    0.45 * vector_similarity
  + 0.20 * graph_proximity
  + 0.15 * recency
  + 0.10 * access_frequency
  + 0.10 * salience
```

`confidence` 与 `recall_score` 分离：

- `confidence` 表示内容可信度；
- `recall_score` 表示当前问题下是否值得被召回。
