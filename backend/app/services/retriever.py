from collections import defaultdict
import numpy as np
from .embeddings import APIEmbeddingProvider, cosine
from .repository import RAGRepository
from ..config import Settings


class HybridRetriever:
    def __init__(self, repo: RAGRepository, settings: Settings, embedder: APIEmbeddingProvider):
        self.repo = repo
        self.settings = settings
        self.embedder = embedder

    async def retrieve(self, query: str, tenant_id: str, top_k: int, acl_tags: list[str] | None = None, mode: str = "hybrid") -> tuple[list[dict], dict]:
        trace = {"query": query, "mode": mode, "fusion": "rrf", "top_k": top_k}
        query_vector = None
        if mode in {"vector", "hybrid"}:
            query_vector = (await self.embedder.aembed([query]))[0]
        if mode == "vector":
            vector = self._vector_search(query_vector, tenant_id, top_k * 3, acl_tags)
            return self._shape(vector[:top_k]), {**trace, "vector_candidates": len(vector), "bm25_candidates": 0}
        if mode == "bm25":
            bm25 = self._bm25_search(query, tenant_id, top_k * 3, acl_tags)
            return self._shape(bm25[:top_k]), {**trace, "vector_candidates": 0, "bm25_candidates": len(bm25)}
        vector = self._vector_search(query_vector, tenant_id, top_k * 4, acl_tags)
        bm25 = self._bm25_search(query, tenant_id, top_k * 4, acl_tags)
        fused = self._rrf_fuse(vector, bm25, top_k * 3)
        diversified = self._mmr(query_vector, fused, top_k)
        return self._shape(diversified), {**trace, "vector_candidates": len(vector), "bm25_candidates": len(bm25), "fused_candidates": len(fused), "diversified": True}

    def _vector_search(self, query_vector: np.ndarray, tenant_id: str, limit: int, acl_tags: list[str] | None) -> list[dict]:
        items = []
        for chunk in self.repo.all_chunks(tenant_id, acl_tags):
            score = cosine(query_vector, chunk["embedding"])
            item = dict(chunk)
            item["vector_score"] = score
            item["bm25_score"] = 0.0
            item["score"] = score
            items.append(item)
        items.sort(key=lambda x: x["score"], reverse=True)
        return items[:limit]

    def _bm25_search(self, query: str, tenant_id: str, limit: int, acl_tags: list[str] | None) -> list[dict]:
        rows = self.repo.fts_search(tenant_id, query, limit, acl_tags)
        if not rows:
            return []
        raw = [abs(float(item.get("bm25_raw", 0.0))) for item in rows]
        hi, lo = max(raw) if raw else 1.0, min(raw) if raw else 0.0
        out = []
        for item in rows:
            val = abs(float(item.get("bm25_raw", 0.0)))
            score = 1.0 - ((val - lo) / (hi - lo + 1e-9)) if hi != lo else 1.0
            copied = dict(item)
            copied["bm25_score"] = score
            copied["vector_score"] = 0.0
            copied["score"] = score
            out.append(copied)
        out.sort(key=lambda x: x["score"], reverse=True)
        return out

    def _rrf_fuse(self, vector: list[dict], bm25: list[dict], limit: int) -> list[dict]:
        k = 60
        acc = defaultdict(float)
        payload = {}
        for rank, item in enumerate(vector, 1):
            cid = item["chunk_id"]
            acc[cid] += self.settings.retrieval_vector_weight / (k + rank)
            payload[cid] = {**payload.get(cid, {}), **item, "vector_score": item.get("vector_score", 0.0)}
        for rank, item in enumerate(bm25, 1):
            cid = item["chunk_id"]
            acc[cid] += self.settings.retrieval_bm25_weight / (k + rank)
            old = payload.get(cid, {})
            payload[cid] = {**old, **item, "vector_score": old.get("vector_score", item.get("vector_score", 0.0)), "bm25_score": item.get("bm25_score", 0.0)}
        results = []
        for cid, score in acc.items():
            item = dict(payload[cid])
            item["score"] = score
            results.append(item)
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:limit]

    def _mmr(self, query_vector: np.ndarray, items: list[dict], top_k: int) -> list[dict]:
        if len(items) <= top_k:
            return items
        selected = []
        rest = items[:]
        while rest and len(selected) < top_k:
            best, best_score = None, -10.0
            for item in rest:
                relevance = cosine(query_vector, item["embedding"])
                diversity_penalty = max([cosine(item["embedding"], s["embedding"]) for s in selected], default=0.0)
                score = 0.72 * relevance - 0.28 * diversity_penalty + item.get("score", 0.0)
                if score > best_score:
                    best, best_score = item, score
            selected.append(best)
            rest.remove(best)
        return selected

    def _shape(self, items: list[dict]) -> list[dict]:
        shaped = []
        for item in items:
            copied = dict(item)
            copied.pop("embedding", None)
            copied.pop("acl_tags", None)
            shaped.append(copied)
        return shaped
