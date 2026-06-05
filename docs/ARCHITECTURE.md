# Architecture

Enterprise RAG Agent 采用 API-only 架构，核心模型能力均由外部 API 提供。系统不包含本地 Embedding、Mock LLM 或本地兜底生成。

## Runtime Modules

```text
FastAPI
  ├─ Document API
  ├─ Retrieval API
  ├─ Ask API
  ├─ Evaluation API
  └─ Stats API

RAGPipeline
  ├─ DocumentParser
  ├─ MarkdownAwareChunker
  ├─ APIEmbeddingProvider
  ├─ HybridRetriever
  ├─ APIReranker
  ├─ AgenticQueryPlanner
  └─ LLMClient

SQLite
  ├─ documents
  ├─ chunks
  ├─ chunks_fts
  ├─ qa_logs
  ├─ eval_sets
  └─ eval_runs
```

## Ingestion Flow

```text
Text / File
  → Parser
  → Chunker
  → Embedding API
  → SQLite chunks
  → SQLite FTS5
```

## Retrieval Flow

```text
Question
  → Embedding API
  → Vector Search
  → BM25 Search
  → RRF Fusion
  → MMR Selection
  → Reranker API
  → Citation Context
```

## Agentic Flow

```text
Question
  → DeepSeek Query Planner
  → sub_queries
  → Hybrid Search per sub_query
  → Rerank per sub_query
  → Merge Citations
  → DeepSeek Answer Generation
```

## Permission Model

Each document can carry `tenant_id` and `acl_tags`. Retrieval first filters by tenant and then checks whether document tags intersect with caller tags. Chunks without ACL tags are public within the tenant.

## Reliability Strategy

The application fails fast when required API keys are missing. `/health` reports missing keys. Runtime endpoints return explicit errors instead of silently falling back to local responses.
