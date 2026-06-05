import hashlib
import json
import uuid
from datetime import datetime
import sqlite3
import numpy as np
from .embeddings import pack_vector, unpack_vector


def now() -> str:
    return datetime.utcnow().isoformat(timespec="seconds")


class RAGRepository:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def add_document(self, tenant_id: str, filename: str, title: str, source_uri: str, text: str, acl_tags: list[str], metadata: dict, chunks: list, embeddings: list[np.ndarray]) -> str:
        doc_id = str(uuid.uuid4())
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        self.conn.execute(
            "INSERT INTO documents(id, tenant_id, filename, title, source_uri, content_hash, acl_tags, metadata, created_at, status) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (doc_id, tenant_id, filename, title, source_uri, digest, json.dumps(acl_tags, ensure_ascii=False), json.dumps(metadata, ensure_ascii=False), now(), "ready")
        )
        for idx, (chunk, vec) in enumerate(zip(chunks, embeddings)):
            chunk_id = str(uuid.uuid4())
            self.conn.execute(
                "INSERT INTO chunks(id, document_id, tenant_id, chunk_index, text, heading_path, token_count, metadata, embedding, embedding_dim, created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (chunk_id, doc_id, tenant_id, idx, chunk.text, chunk.heading_path, chunk.token_count, json.dumps(chunk.metadata, ensure_ascii=False), pack_vector(vec), len(vec), now())
            )
            self.conn.execute(
                "INSERT INTO chunks_fts(chunk_id, tenant_id, document_id, text, heading_path) VALUES(?,?,?,?,?)",
                (chunk_id, tenant_id, doc_id, chunk.text, chunk.heading_path)
            )
        self.conn.commit()
        return doc_id

    def list_documents(self, tenant_id: str) -> list[dict]:
        rows = self.conn.execute("SELECT d.*, COUNT(c.id) AS chunks FROM documents d LEFT JOIN chunks c ON d.id=c.document_id WHERE d.tenant_id=? GROUP BY d.id ORDER BY d.created_at DESC", (tenant_id,)).fetchall()
        return [dict(row) for row in rows]

    def delete_document(self, doc_id: str) -> None:
        chunk_ids = [row["id"] for row in self.conn.execute("SELECT id FROM chunks WHERE document_id=?", (doc_id,)).fetchall()]
        for cid in chunk_ids:
            self.conn.execute("DELETE FROM chunks_fts WHERE chunk_id=?", (cid,))
        self.conn.execute("DELETE FROM documents WHERE id=?", (doc_id,))
        self.conn.commit()

    def all_chunks(self, tenant_id: str, acl_tags: list[str] | None = None) -> list[dict]:
        rows = self.conn.execute("SELECT c.*, d.title, d.filename, d.source_uri, d.acl_tags FROM chunks c JOIN documents d ON c.document_id=d.id WHERE c.tenant_id=?", (tenant_id,)).fetchall()
        return [self._row_to_chunk(row, acl_tags) for row in rows if self._allowed(row["acl_tags"], acl_tags)]

    def fts_search(self, tenant_id: str, query: str, limit: int, acl_tags: list[str] | None = None) -> list[dict]:
        q = self._fts_query(query)
        if not q:
            return []
        rows = self.conn.execute(
            """
            SELECT c.*, d.title, d.filename, d.source_uri, d.acl_tags, bm25(chunks_fts) AS bm25
            FROM chunks_fts JOIN chunks c ON chunks_fts.chunk_id=c.id JOIN documents d ON c.document_id=d.id
            WHERE chunks_fts MATCH ? AND chunks_fts.tenant_id=?
            ORDER BY bm25(chunks_fts) LIMIT ?
            """,
            (q, tenant_id, limit * 3)
        ).fetchall()
        results = []
        for row in rows:
            if self._allowed(row["acl_tags"], acl_tags):
                item = self._row_to_chunk(row, acl_tags)
                item["bm25_raw"] = float(row["bm25"])
                results.append(item)
        return results[:limit]

    def get_chunk(self, chunk_id: str) -> dict | None:
        row = self.conn.execute("SELECT c.*, d.title, d.filename, d.source_uri, d.acl_tags FROM chunks c JOIN documents d ON c.document_id=d.id WHERE c.id=?", (chunk_id,)).fetchone()
        return self._row_to_chunk(row, None) if row else None

    def save_qa_log(self, tenant_id: str, question: str, answer: str, citations: list[dict], trace: dict) -> str:
        log_id = str(uuid.uuid4())
        self.conn.execute(
            "INSERT INTO qa_logs(id, tenant_id, question, answer, citations, retrieval_trace, created_at) VALUES(?,?,?,?,?,?,?)",
            (log_id, tenant_id, question, answer, json.dumps(citations, ensure_ascii=False), json.dumps(trace, ensure_ascii=False), now())
        )
        self.conn.commit()
        return log_id

    def stats(self, tenant_id: str) -> dict:
        d = self.conn.execute("SELECT COUNT(*) AS n FROM documents WHERE tenant_id=?", (tenant_id,)).fetchone()["n"]
        c = self.conn.execute("SELECT COUNT(*) AS n FROM chunks WHERE tenant_id=?", (tenant_id,)).fetchone()["n"]
        q = self.conn.execute("SELECT COUNT(*) AS n FROM qa_logs WHERE tenant_id=?", (tenant_id,)).fetchone()["n"]
        return {"documents": d, "chunks": c, "qa_logs": q}

    def _row_to_chunk(self, row, acl_tags: list[str] | None) -> dict:
        metadata = json.loads(row["metadata"] or "{}")
        acl = json.loads(row["acl_tags"] or "[]")
        return {
            "chunk_id": row["id"],
            "document_id": row["document_id"],
            "title": row["title"],
            "filename": row["filename"],
            "source_uri": row["source_uri"],
            "text": row["text"],
            "heading_path": row["heading_path"],
            "token_count": row["token_count"],
            "metadata": metadata,
            "acl_tags": acl,
            "embedding": unpack_vector(row["embedding"], row["embedding_dim"]),
        }

    def _allowed(self, acl_json: str, user_tags: list[str] | None) -> bool:
        doc_tags = set(json.loads(acl_json or "[]"))
        if not doc_tags:
            return True
        return bool(doc_tags.intersection(set(user_tags or [])))

    def _fts_query(self, query: str) -> str:
        parts = [p.replace('"', '') for p in query.split() if p.strip()]
        return " OR ".join(parts[:12])
