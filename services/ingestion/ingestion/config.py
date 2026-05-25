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

    chunk_size: int = 1000
    chunk_overlap: int = 100

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    gutenberg_base_url: str = "https://www.gutenberg.org"


settings = Settings()
