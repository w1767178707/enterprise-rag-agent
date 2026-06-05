import httpx
from ..config import Settings


class APIReranker:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.requests = 0
        self.last_error = ""

    async def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        if not candidates:
            return []
        if not self.settings.reranker_api_key:
            raise RuntimeError("RERANKER_API_KEY is required")
        documents = [self._doc_text(item) for item in candidates]
        payload = {
            "model": self.settings.reranker_model,
            "input": {"query": query, "documents": documents},
            "parameters": {"return_documents": False, "top_n": min(top_k, len(documents))},
        }
        headers = {
            "Authorization": f"Bearer {self.settings.reranker_api_key}",
            "Content-Type": "application/json",
        }
        try:
            async with httpx.AsyncClient(timeout=self.settings.reranker_timeout_seconds) as client:
                resp = await client.post(self.settings.reranker_base_url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
            self.requests += 1
            results = data.get("output", {}).get("results", [])
            reranked = []
            for result in results:
                index = int(result.get("index", 0))
                if 0 <= index < len(candidates):
                    item = dict(candidates[index])
                    score = float(result.get("relevance_score", item.get("score", 0.0)))
                    item["rerank_score"] = score
                    item["score"] = score
                    reranked.append(item)
            seen = {item["chunk_id"] for item in reranked}
            for item in candidates:
                if item["chunk_id"] not in seen and len(reranked) < top_k:
                    copied = dict(item)
                    copied["rerank_score"] = float(copied.get("score", 0.0))
                    reranked.append(copied)
            return reranked[:top_k]
        except Exception as exc:
            self.last_error = str(exc)
            raise

    def _doc_text(self, item: dict) -> str:
        heading = item.get("heading_path", "")
        title = item.get("title", "")
        text = item.get("text", "")
        return f"{title}\n{heading}\n{text}".strip()
