from typing import Any, Literal
from pydantic import BaseModel, Field


class DocumentTextIn(BaseModel):
    title: str
    text: str
    source_uri: str = "manual"
    tenant_id: str = "default"
    acl_tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrieveRequest(BaseModel):
    query: str
    tenant_id: str = "default"
    top_k: int = 8
    acl_tags: list[str] = Field(default_factory=list)
    mode: Literal["vector", "bm25", "hybrid"] = "hybrid"
    use_rerank: bool = True


class AskRequest(BaseModel):
    question: str
    tenant_id: str = "default"
    acl_tags: list[str] = Field(default_factory=list)
    mode: Literal["hybrid", "agentic"] = "agentic"
    top_k: int = 8
    conversation_id: str | None = None
    require_citations: bool = True


class EvalItem(BaseModel):
    question: str
    expected_doc_ids: list[str] = Field(default_factory=list)
    expected_keywords: list[str] = Field(default_factory=list)


class EvalRunRequest(BaseModel):
    name: str = "ad-hoc"
    items: list[EvalItem]
    tenant_id: str = "default"
    top_k: int = 8


class ChunkOut(BaseModel):
    chunk_id: str
    document_id: str
    title: str
    text: str
    heading_path: str
    score: float
    vector_score: float = 0.0
    bm25_score: float = 0.0
    rerank_score: float = 0.0
    source_uri: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class AskResponse(BaseModel):
    answer: str
    citations: list[ChunkOut]
    retrieval_trace: dict[str, Any]
    model: str
    used_llm: bool
