import json
from pathlib import Path
from ..config import Settings
from .agentic import AgenticQueryPlanner
from .chunker import MarkdownAwareChunker
from .embeddings import APIEmbeddingProvider
from .llm import LLMClient
from .parser import DocumentParser
from .repository import RAGRepository
from .retriever import HybridRetriever
from .reranker import APIReranker


class RAGPipeline:
    def __init__(self, repo: RAGRepository, settings: Settings, llm: LLMClient | None = None):
        self.repo = repo
        self.settings = settings
        self.llm = llm or LLMClient(settings)
        self.parser = DocumentParser()
        self.chunker = MarkdownAwareChunker(settings.chunk_target_chars, settings.chunk_overlap_chars)
        self.embedder = APIEmbeddingProvider(settings)
        self.retriever = HybridRetriever(repo, settings, self.embedder)
        self.reranker = APIReranker(settings)
        self.planner = AgenticQueryPlanner(self.llm, settings)

    async def ingest_text(self, title: str, text: str, tenant_id: str, filename: str = "manual.txt", source_uri: str = "manual", acl_tags: list[str] | None = None, metadata: dict | None = None) -> dict:
        chunks = self.chunker.chunk(text, {"title": title, **(metadata or {})})
        embeddings = await self.embedder.aembed([chunk.text for chunk in chunks])
        doc_id = self.repo.add_document(tenant_id, filename, title, source_uri, text, acl_tags or [], metadata or {}, chunks, embeddings)
        return {"document_id": doc_id, "chunks": len(chunks), "title": title}

    async def ingest_file(self, path: str, tenant_id: str, acl_tags: list[str] | None = None, metadata: dict | None = None) -> dict:
        text = self.parser.parse_path(path)
        title = Path(path).stem
        return await self.ingest_text(title, text, tenant_id, Path(path).name, str(path), acl_tags, metadata)

    async def retrieve(self, query: str, tenant_id: str, top_k: int, acl_tags: list[str] | None = None, mode: str = "hybrid", use_rerank: bool = True) -> tuple[list[dict], dict]:
        candidates, trace = await self.retriever.retrieve(query, tenant_id, top_k, acl_tags, mode)
        if use_rerank:
            candidates = await self.reranker.rerank(query, candidates, min(top_k, self.settings.rerank_top_k))
            trace["rerank"] = self.settings.reranker_model
        return candidates[:top_k], trace

    async def ask(self, question: str, tenant_id: str, top_k: int, acl_tags: list[str] | None = None, mode: str = "agentic", require_citations: bool = True) -> dict:
        trace = {"mode": mode}
        if mode == "agentic":
            plan = await self.planner.plan(question, tenant_id)
            all_hits = []
            for sub_query in plan["sub_queries"]:
                hits, sub_trace = await self.retrieve(sub_query, tenant_id, top_k, acl_tags, "hybrid", True)
                for h in hits:
                    item = dict(h)
                    item["sub_query"] = sub_query
                    all_hits.append(item)
            citations = self._merge_hits(all_hits, top_k)
            trace.update({"plan": plan, "retrieval_rounds": len(plan["sub_queries"])})
        else:
            citations, ret_trace = await self.retrieve(question, tenant_id, top_k, acl_tags, "hybrid", True)
            trace.update(ret_trace)
        answer_result = await self._answer(question, citations, require_citations)
        trace["citation_count"] = len(citations)
        trace["faithfulness_guard"] = "answer_must_use_given_context_or_admit_unknown"
        shaped = [self._citation_shape(c) for c in citations]
        self.repo.save_qa_log(tenant_id, question, answer_result["answer"], shaped, trace)
        return {"answer": answer_result["answer"], "citations": shaped, "retrieval_trace": trace, "model": answer_result["model"], "used_llm": answer_result["used_llm"]}

    async def _answer(self, question: str, citations: list[dict], require_citations: bool) -> dict:
        context = []
        for idx, c in enumerate(citations, 1):
            text = c["text"].strip().replace("\n", " ")
            context.append(f"[{idx}] 标题：{c['title']}；章节：{c.get('heading_path','')}；片段：{text[:1200]}")
        system = "你是企业级 RAG 问答助手。只能基于给定资料回答，不足则说明缺少依据。回答必须包含引用编号，如 [1][2]。不要编造来源。"
        user = f"问题：{question}\n\n资料：\n" + "\n".join(context)
        result = await self.llm.chat([{"role": "system", "content": system}, {"role": "user", "content": user}], json_mode=False, purpose="rag_answer")
        content = result["content"].strip()
        if require_citations and citations and "[1]" not in content:
            content += "\n\n依据：" + " ".join(f"[{i}]" for i in range(1, min(3, len(citations)) + 1))
        return {"answer": content, "model": result["model"], "used_llm": result["used_llm"]}

    def _merge_hits(self, hits: list[dict], top_k: int) -> list[dict]:
        acc: dict[str, dict] = {}
        for rank, h in enumerate(hits, 1):
            cid = h["chunk_id"]
            score = h.get("score", 0.0) + 1.0 / (60 + rank)
            if cid not in acc or score > acc[cid].get("score", 0.0):
                acc[cid] = {**h, "score": score}
        out = list(acc.values())
        out.sort(key=lambda x: x.get("score", 0.0), reverse=True)
        return out[:top_k]

    def _citation_shape(self, item: dict) -> dict:
        return {
            "chunk_id": item["chunk_id"],
            "document_id": item["document_id"],
            "title": item["title"],
            "text": item["text"],
            "heading_path": item.get("heading_path", ""),
            "score": float(item.get("score", 0.0)),
            "vector_score": float(item.get("vector_score", 0.0)),
            "bm25_score": float(item.get("bm25_score", 0.0)),
            "rerank_score": float(item.get("rerank_score", 0.0)),
            "source_uri": item.get("source_uri", ""),
            "metadata": item.get("metadata", {}),
        }
