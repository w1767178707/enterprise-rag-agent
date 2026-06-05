import json
import shutil
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from .config import get_settings
from .database import connect
from .schemas import AskRequest, DocumentTextIn, EvalRunRequest, RetrieveRequest
from .services.evaluator import RAGEvaluator
from .services.llm import LLMClient
from .services.rag_pipeline import RAGPipeline
from .services.repository import RAGRepository

settings = get_settings()
conn = connect(settings.database_path)
repo = RAGRepository(conn)
llm = LLMClient(settings)
pipeline = RAGPipeline(repo, settings, llm)
app = FastAPI(title=settings.app_name, version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
frontend_dir = Path(__file__).resolve().parents[2] / "frontend"
if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")


@app.get("/")
async def root():
    return {"name": settings.app_name, "ui": "/ui", "docs": "/docs", "version": "2.0.0"}


@app.get("/ui")
async def ui():
    return FileResponse(str(frontend_dir / "index.html"))


@app.get("/health")
async def health():
    missing = settings.validate_api_keys()
    return {
        "status": "ready" if not missing else "missing_api_keys",
        "missing": missing,
        "llm_model": settings.llm_model,
        "embedding_model": settings.embedding_model,
        "reranker_model": settings.reranker_model,
    }


@app.post("/documents/text")
async def ingest_text(payload: DocumentTextIn):
    _require_api_keys()
    return await pipeline.ingest_text(payload.title, payload.text, payload.tenant_id, payload.title + ".txt", payload.source_uri, payload.acl_tags, payload.metadata)


@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...), tenant_id: str = Form("default"), acl_tags: str = Form("[]")):
    _require_api_keys()
    upload_path = Path(settings.upload_dir) / file.filename
    with upload_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        tags = json.loads(acl_tags)
    except Exception:
        tags = []
    return await pipeline.ingest_file(str(upload_path), tenant_id, tags, {"uploaded_filename": file.filename})


@app.get("/documents")
async def list_documents(tenant_id: str = "default"):
    return repo.list_documents(tenant_id)


@app.delete("/documents/{document_id}")
async def delete_document(document_id: str):
    repo.delete_document(document_id)
    return {"deleted": document_id}


@app.post("/retrieve")
async def retrieve(payload: RetrieveRequest):
    _require_api_keys()
    hits, trace = await pipeline.retrieve(payload.query, payload.tenant_id, payload.top_k, payload.acl_tags, payload.mode, payload.use_rerank)
    return {"results": [pipeline._citation_shape(h) for h in hits], "trace": trace}


@app.post("/ask")
async def ask(payload: AskRequest):
    _require_api_keys()
    return await pipeline.ask(payload.question, payload.tenant_id, payload.top_k, payload.acl_tags, payload.mode, payload.require_citations)


@app.post("/eval/run")
async def eval_run(payload: EvalRunRequest):
    _require_api_keys()
    evaluator = RAGEvaluator(pipeline)
    return await evaluator.run(payload.items, payload.tenant_id, payload.top_k)


@app.get("/stats")
async def stats(tenant_id: str = "default"):
    return {
        **repo.stats(tenant_id),
        "llm_real_requests": llm.real_requests,
        "llm_failed_requests": llm.failed_requests,
        "llm_last_error": llm.last_error,
        "llm_recent_calls": llm.recent_calls,
        "embedding_requests": pipeline.embedder.requests,
        "embedding_last_error": pipeline.embedder.last_error,
        "reranker_requests": pipeline.reranker.requests,
        "reranker_last_error": pipeline.reranker.last_error,
    }


def _require_api_keys() -> None:
    missing = settings.validate_api_keys()
    if missing:
        raise HTTPException(status_code=500, detail={"message": "API keys are required", "missing": missing})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=settings.host, port=settings.port, reload=False)
