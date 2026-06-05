import math
from .rag_pipeline import RAGPipeline


class RAGEvaluator:
    def __init__(self, pipeline: RAGPipeline):
        self.pipeline = pipeline

    async def run(self, items: list, tenant_id: str, top_k: int) -> dict:
        rows = []
        for item in items:
            hits, trace = await self.pipeline.retrieve(item.question, tenant_id, top_k, [], "hybrid", True)
            doc_ids = [h["document_id"] for h in hits]
            expected = set(item.expected_doc_ids)
            recall = len(expected.intersection(doc_ids)) / max(1, len(expected)) if expected else 0.0
            precision = len(expected.intersection(doc_ids)) / max(1, len(doc_ids)) if expected else 0.0
            mrr = self._mrr(doc_ids, expected)
            ndcg = self._ndcg(doc_ids, expected, top_k)
            answer = await self.pipeline.ask(item.question, tenant_id, top_k, [], "hybrid", True)
            kw_hit = self._keyword_hit(answer["answer"], item.expected_keywords)
            rows.append({
                "question": item.question,
                "recall_at_k": recall,
                "precision_at_k": precision,
                "mrr": mrr,
                "ndcg_at_k": ndcg,
                "answer_keyword_hit": kw_hit,
                "retrieved_doc_ids": doc_ids,
                "trace": trace,
            })
        summary = self._summary(rows)
        return {"summary": summary, "items": rows}

    def _mrr(self, doc_ids: list[str], expected: set[str]) -> float:
        for i, doc_id in enumerate(doc_ids, 1):
            if doc_id in expected:
                return 1.0 / i
        return 0.0

    def _ndcg(self, doc_ids: list[str], expected: set[str], top_k: int) -> float:
        dcg = 0.0
        for i, doc_id in enumerate(doc_ids[:top_k], 1):
            rel = 1.0 if doc_id in expected else 0.0
            dcg += rel / math.log2(i + 1)
        ideal_hits = min(len(expected), top_k)
        idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
        return dcg / idcg if idcg else 0.0

    def _keyword_hit(self, answer: str, keywords: list[str]) -> float:
        if not keywords:
            return 0.0
        return sum(1 for kw in keywords if kw.lower() in answer.lower()) / len(keywords)

    def _summary(self, rows: list[dict]) -> dict:
        if not rows:
            return {}
        keys = ["recall_at_k", "precision_at_k", "mrr", "ndcg_at_k", "answer_keyword_hit"]
        return {key: sum(row[key] for row in rows) / len(rows) for key in keys} | {"count": len(rows)}
