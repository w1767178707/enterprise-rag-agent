from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Enterprise RAG Agent"
    app_env: str = "production"
    host: str = "127.0.0.1"
    port: int = 8010
    database_path: str = "./data/rag.sqlite3"
    upload_dir: str = "./data/uploads"
    tenant_id: str = "default"
    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-v4-flash"
    deepseek_api_key: str = ""
    llm_timeout_seconds: int = 60
    llm_max_tokens: int = 1600
    llm_temperature: float = 0.2
    embedding_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    embedding_model: str = "text-embedding-v4"
    embedding_api_key: str = ""
    embedding_dimensions: int = 1024
    embedding_timeout_seconds: int = 60
    embedding_batch_size: int = 10
    reranker_base_url: str = "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
    reranker_model: str = "gte-rerank-v2"
    reranker_api_key: str = ""
    reranker_timeout_seconds: int = 60
    chunk_target_chars: int = 900
    chunk_overlap_chars: int = 120
    retrieval_top_k: int = 8
    retrieval_vector_weight: float = 0.55
    retrieval_bm25_weight: float = 0.45
    rerank_top_k: int = 6
    agentic_max_sub_queries: int = 4
    answer_require_citations: bool = True
    model_config = SettingsConfigDict(env_file=("../.env", ".env"), env_file_encoding="utf-8", extra="ignore")

    def ensure_dirs(self) -> None:
        Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        Path(self.upload_dir).mkdir(parents=True, exist_ok=True)

    @property
    def llm_api_key(self) -> str:
        return self.deepseek_api_key

    def validate_api_keys(self) -> list[str]:
        missing = []
        if not self.deepseek_api_key:
            missing.append("DEEPSEEK_API_KEY")
        if not self.embedding_api_key:
            missing.append("EMBEDDING_API_KEY")
        if not self.reranker_api_key:
            missing.append("RERANKER_API_KEY")
        return missing


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
