import httpx
import numpy as np
from ..config import Settings


class APIEmbeddingProvider:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.requests = 0
        self.last_error = ""

    async def aembed(self, texts: list[str]) -> list[np.ndarray]:
        if not self.settings.embedding_api_key:
            raise RuntimeError("EMBEDDING_API_KEY is required")
        vectors: list[np.ndarray] = []
        batch_size = max(1, self.settings.embedding_batch_size)
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            vectors.extend(await self._request(batch))
        return vectors

    async def _request(self, texts: list[str]) -> list[np.ndarray]:
        url = self.settings.embedding_base_url.rstrip("/") + "/embeddings"
        payload = {
            "model": self.settings.embedding_model,
            "input": texts,
            "encoding_format": "float",
            "dimensions": self.settings.embedding_dimensions,
        }
        headers = {
            "Authorization": f"Bearer {self.settings.embedding_api_key}",
            "Content-Type": "application/json",
        }
        try:
            async with httpx.AsyncClient(timeout=self.settings.embedding_timeout_seconds) as client:
                resp = await client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
            self.requests += 1
            items = sorted(data.get("data", []), key=lambda item: item.get("index", 0))
            result = []
            for item in items:
                arr = np.array(item["embedding"], dtype=np.float32)
                norm = float(np.linalg.norm(arr))
                result.append(arr / norm if norm > 0 else arr)
            if len(result) != len(texts):
                raise RuntimeError(f"Embedding API returned {len(result)} vectors for {len(texts)} inputs")
            return result
        except Exception as exc:
            self.last_error = str(exc)
            raise


def pack_vector(vec: np.ndarray) -> bytes:
    return vec.astype(np.float32).tobytes()


def unpack_vector(blob: bytes, dim: int) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32, count=dim)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)
