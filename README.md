# Enterprise RAG Agent

Enterprise RAG Agent 是一个 API-only 的企业级知识库问答与 Agentic Retrieval 系统。项目不包含本地 Hashing Embedding、Mock LLM 或本地兜底生成，核心链路全部依赖真实 API Key：DeepSeek 负责生成与查询规划，通义 / DashScope 兼容 Embedding API 负责向量化，DashScope Reranker API 负责语义重排序。

文档解析、标题感知分块、Embedding 索引、SQLite FTS5 全文检索、向量检索、BM25 + Vector Hybrid Search、RRF 融合、MMR 多样性控制、API Rerank、Agentic 多查询规划、引用回答、权限过滤、评估指标与前端可视化。

## 项目亮点

- API-only 架构：LLM、Embedding、Reranker 均通过真实 API 调用，不提供本地 mock 或 hashing fallback。
- Agentic RAG：由 LLM 将用户问题拆解为多路 sub-query，覆盖关键词检索、语义改写和问题分解。
- 混合检索：结合 SQLite FTS5 BM25 与向量相似度检索，再通过 RRF 融合多路结果。
- MMR 多样性：对融合候选集做多样性约束，减少上下文重复。
- 真实重排序：调用 DashScope Reranker API，对候选片段进行语义重排。
- 引用回答：答案必须基于检索片段生成，并返回可追溯 citation。
- 权限过滤：支持 tenant_id 与 acl_tags，检索前过滤无权限文档。
- RAG 评估：支持 Recall@k、Precision@k、MRR、nDCG 和关键词命中率。
- 文档解析：支持 TXT、Markdown、HTML、PDF、DOCX。
- 工程化：FastAPI、Swagger、SQLite、Docker Compose、Web 前端、GitHub-ready 目录结构。

## 技术栈

| 模块 | 技术 |
| --- | --- |
| 后端 | Python, FastAPI, Uvicorn, Pydantic |
| LLM | DeepSeek OpenAI-Compatible Chat Completions |
| Embedding | DashScope OpenAI-Compatible Embeddings, text-embedding-v4 |
| Rerank | DashScope Text Rerank API, gte-rerank-v2 / qwen3-rerank |
| 存储 | SQLite, SQLite FTS5 |
| 检索 | Vector Search, BM25, Hybrid Search, RRF, MMR |
| 文档解析 | pypdf, python-docx, BeautifulSoup |
| 前端 | HTML, CSS, JavaScript, Fetch API |
| 部署 | Docker, Docker Compose |

## RAG 架构

```text
文档上传 / 文本写入
        ↓
Document Parser
        ↓
Markdown-aware Chunker
        ↓
Embedding API
        ↓
SQLite chunks + SQLite FTS5
        ↓
用户问题
        ↓
Agentic Query Planner
        ↓
Vector Search + BM25 Search
        ↓
RRF Fusion
        ↓
MMR Diversity Selection
        ↓
Reranker API
        ↓
Context Builder
        ↓
DeepSeek Answer Generation
        ↓
Answer with Citations + QA Log
```

## 目录结构

```text
enterprise-rag-agent/
  backend/
    app/
      main.py
      config.py
      database.py
      schemas.py
      services/
        agentic.py
        chunker.py
        embeddings.py
        evaluator.py
        llm.py
        parser.py
        rag_pipeline.py
        repository.py
        reranker.py
        retriever.py
    requirements.txt
  frontend/
    index.html
    app.js
    styles.css
  docs/
    API.md
    ARCHITECTURE.md
    RAG_EVALUATION.md
  scripts/
    run_windows.bat
    publish_github.bat
  Dockerfile
  docker-compose.yml
  .env.example
  .gitignore
  README.md
```

## 环境变量

复制配置文件：

```bat
copy .env.example .env
```

编辑 `.env`：

```env
APP_ENV=production
HOST=127.0.0.1
PORT=8010
DATABASE_PATH=./data/rag.sqlite3
UPLOAD_DIR=./data/uploads
TENANT_ID=default
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-v4-flash
DEEPSEEK_API_KEY=你的DeepSeek API Key
LLM_TIMEOUT_SECONDS=60
LLM_MAX_TOKENS=1600
LLM_TEMPERATURE=0.2
EMBEDDING_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
EMBEDDING_MODEL=text-embedding-v4
EMBEDDING_API_KEY=你的DashScope API Key
EMBEDDING_DIMENSIONS=1024
EMBEDDING_TIMEOUT_SECONDS=60
EMBEDDING_BATCH_SIZE=10
RERANKER_BASE_URL=https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank
RERANKER_MODEL=gte-rerank-v2
RERANKER_API_KEY=你的DashScope API Key
RERANKER_TIMEOUT_SECONDS=60
CHUNK_TARGET_CHARS=900
CHUNK_OVERLAP_CHARS=120
RETRIEVAL_TOP_K=8
RETRIEVAL_VECTOR_WEIGHT=0.55
RETRIEVAL_BM25_WEIGHT=0.45
RERANK_TOP_K=6
AGENTIC_MAX_SUB_QUERIES=4
ANSWER_REQUIRE_CITATIONS=true
```

## 本地运行

Windows CMD：

```bat
cd enterprise-rag-agent
copy .env.example .env
notepad .env
cd backend
python -m venv .venv
call .venv\Scripts\activate
pip install -r requirements.txt
python -m app.main
```

访问：

```text
http://127.0.0.1:8010/ui
http://127.0.0.1:8010/docs
http://127.0.0.1:8010/health
```

也可以使用脚本：

```bat
scripts\run_windows.bat
```

## Docker 运行

```bat
docker compose up --build
```

Docker 运行前同样需要准备 `.env` 并填写 API Key。

## API 使用

### 检查 API Key 状态

```bat
curl http://127.0.0.1:8010/health
```

返回：

```json
{
  "status": "ready",
  "missing": [],
  "llm_model": "deepseek-v4-flash",
  "embedding_model": "text-embedding-v4",
  "reranker_model": "gte-rerank-v2"
}
```

### 写入文本

```bat
curl -X POST http://127.0.0.1:8010/documents/text ^
  -H "Content-Type: application/json" ^
  -d "{\"title\":\"RAG 权限规范\",\"text\":\"检索前必须进行 tenant_id 和 acl_tags 过滤，避免越权召回。\",\"tenant_id\":\"default\",\"acl_tags\":[\"security\"]}"
```

### 上传文件

```bat
curl -X POST http://127.0.0.1:8010/documents/upload ^
  -F "file=@demo.pdf" ^
  -F "tenant_id=default" ^
  -F "acl_tags=[\"security\"]"
```

### 检索

```bat
curl -X POST http://127.0.0.1:8010/retrieve ^
  -H "Content-Type: application/json" ^
  -d "{\"query\":\"为什么 RAG 要做权限过滤？\",\"tenant_id\":\"default\",\"acl_tags\":[\"security\"],\"mode\":\"hybrid\",\"use_rerank\":true}"
```

### 提问

```bat
curl -X POST http://127.0.0.1:8010/ask ^
  -H "Content-Type: application/json" ^
  -d "{\"question\":\"系统如何通过权限过滤和引用溯源降低风险？\",\"tenant_id\":\"default\",\"acl_tags\":[\"security\"],\"mode\":\"agentic\",\"top_k\":8}"
```

### 评估

```bat
curl -X POST http://127.0.0.1:8010/eval/run ^
  -H "Content-Type: application/json" ^
  -d "{\"name\":\"security-rag-eval\",\"tenant_id\":\"default\",\"top_k\":8,\"items\":[{\"question\":\"RAG 为什么需要权限过滤？\",\"expected_doc_ids\":[],\"expected_keywords\":[\"权限\",\"过滤\",\"越权\"]}]}"
```

## 深度 RAG 设计说明

### 1. 文档解析

系统根据文件后缀选择解析器：TXT / Markdown 直接读取，HTML 使用 BeautifulSoup 抽取正文，PDF 使用 pypdf 抽取页面文本，DOCX 使用 python-docx 读取段落。解析后的文本进入统一分块流程。

### 2. 标题感知分块

`MarkdownAwareChunker` 会识别 Markdown 标题层级，并将 chunk 与 `heading_path` 绑定。每个 chunk 保留标题路径、字符数、策略名称和 token 估算。相比固定窗口切分，这种方式更容易保留文档结构。

### 3. Embedding API 索引

写入知识库时，系统调用 Embedding API 为每个 chunk 生成向量，并将向量以 float32 blob 保存到 SQLite。默认模型为 `text-embedding-v4`，默认维度为 1024。项目不提供本地 hashing embedding fallback，缺少 `EMBEDDING_API_KEY` 会直接报错。

### 4. BM25 + Vector Hybrid Search

检索阶段同时执行两路召回：

- 向量检索用于语义相似召回。
- SQLite FTS5 BM25 用于关键词和精确术语召回。

两路结果通过 RRF 融合，避免单一路径遗漏有效证据。

### 5. MMR 多样性控制

RRF 融合后，系统使用 MMR 选择最终候选，兼顾查询相关性与结果多样性，减少多个 chunk 都来自同一段重复上下文的问题。

### 6. Reranker API

候选片段进入 DashScope Reranker API 进行语义重排序。默认模型为 `gte-rerank-v2`，也可以替换为 `qwen3-rerank`。缺少 `RERANKER_API_KEY` 会直接报错。

### 7. Agentic Query Planning

当请求模式为 `agentic` 时，系统先调用 DeepSeek 输出 JSON 查询计划：

```json
{
  "intent": "explain_security_rag",
  "sub_queries": [
    "RAG 权限过滤",
    "检索前 ACL 过滤",
    "引用溯源 降低幻觉"
  ],
  "filters": {},
  "need_more_context": false
}
```

每个 sub-query 都会独立走 Hybrid Search + Rerank，最后再融合为统一引用上下文。

### 8. 引用回答与幻觉约束

生成回答时，Prompt 明确要求模型只能基于给定片段回答，证据不足时必须说明缺少依据，并在答案中使用 `[1][2]` 形式引用片段编号。系统会保存问题、答案、引用和检索链路，便于复盘。

### 9. 权限过滤

文档写入时可以配置 `acl_tags`。检索时必须提供用户拥有的 `acl_tags`，系统只召回无标签公开文档或与用户标签有交集的文档。过滤发生在检索前，避免越权片段进入 Prompt。

### 10. RAG 评估

评估接口会针对问题集合计算：

- Recall@k
- Precision@k
- MRR
- nDCG@k
- Answer Keyword Hit

这可以用于比较 chunk 大小、top_k、rerank 模型、query planning 策略对检索质量的影响。

## 和 Agent 项目的联动方式

该项目可以作为 CyberOffice Agent OS 的外部知识库工具：

```text
CyberOffice Agent
      ↓
调用 /ask 或 /retrieve
      ↓
Enterprise RAG Agent
      ↓
返回带引用知识片段
      ↓
Agent 基于证据生成行为计划
```

例如安全合规 Agent 可以检索权限控制规范，产品经理 Agent 可以检索 PRD 文档，算法工程师 Agent 可以检索 Prompt 实验记录。
