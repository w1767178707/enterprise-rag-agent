# API

## GET /health

Returns model configuration and API key readiness.

## POST /documents/text

Writes plain text or Markdown into the knowledge base. The endpoint calls the Embedding API during ingestion.

Request:

```json
{
  "title": "RAG Security Policy",
  "text": "retrieval must filter ACL tags before context assembly",
  "tenant_id": "default",
  "acl_tags": ["security"],
  "metadata": {"owner": "ai-platform"}
}
```

## POST /documents/upload

Uploads TXT, Markdown, HTML, PDF or DOCX files. The endpoint parses the document, chunks it and calls the Embedding API.

## GET /documents

Lists indexed documents for one tenant.

## DELETE /documents/{document_id}

Deletes a document and all related chunks.

## POST /retrieve

Runs retrieval without answer generation.

```json
{
  "query": "why should RAG filter permissions before retrieval",
  "tenant_id": "default",
  "acl_tags": ["security"],
  "mode": "hybrid",
  "use_rerank": true,
  "top_k": 8
}
```

## POST /ask

Runs full RAG answer generation.

```json
{
  "question": "How does the system reduce hallucination?",
  "tenant_id": "default",
  "acl_tags": ["security"],
  "mode": "agentic",
  "top_k": 8,
  "require_citations": true
}
```

## POST /eval/run

Runs retrieval evaluation with Recall@k, Precision@k, MRR, nDCG and answer keyword hit.

## GET /stats

Returns document counts, chunk counts, QA logs and API call statistics.
