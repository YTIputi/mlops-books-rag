from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    s3_endpoint: str = "http://minio:9000"
    s3_access_key: str = "minioadmin"
    s3_secret_key: str = "minioadmin"
    s3_bucket_books: str = "books"
    s3_bucket_chunks: str = "chunks"

    qdrant_url: str = "http://qdrant:6333"
    qdrant_collection: str = "book_chunks"

    mlflow_uri: str = "http://mlflow:5000"

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    enable_reranker: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_top_n: int = 20
    rerank_top_k: int = 5

    llm_provider: str = "ollama"


    ollama_host: str = "http://host.docker.internal:11434"
    ollama_model: str = "llama3.2:3b"

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    rag_top_k: int = 5
    rag_temperature: float = 0.2

    @property
    def llm_base_url(self) -> str:
        """Return OpenAI-compatible base URL based on configured provider."""
        if self.llm_provider == "ollama":
            return f"{self.ollama_host}/v1"
        if self.llm_provider == "openai":
            return "https://api.openai.com/v1"
        raise ValueError(f"Unknown LLM provider: {self.llm_provider}")

    @property
    def llm_api_key(self) -> str:
        if self.llm_provider == "ollama":
            return "ollama"
        return self.openai_api_key

    @property
    def llm_model(self) -> str:
        if self.llm_provider == "ollama":
            return self.ollama_model
        return self.openai_model


settings = Settings()
