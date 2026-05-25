from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(5, ge=1, le=20)


class SearchHit(BaseModel):
    score: float
    book_id: int
    title: str
    author: str
    chunk_idx: int
    text: str


class SearchResponse(BaseModel):
    query: str
    hits: list[SearchHit]



class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(5, ge=1, le=20)
    use_reranker: bool | None = Field(
        None,
        description="Override settings.enable_reranker for this request. None = use default.",
    )


class Source(BaseModel):
    title: str
    author: str
    chunk_idx: int
    score: float
    rerank_score: float | None = None


class ChatMetrics(BaseModel):
    retrieval_ms: float
    reranker_ms: float
    llm_ms: float
    total_ms: float


class ChatPipeline(BaseModel):
    used_reranker: bool
    retrieval_n: int
    rerank_to_k: int


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    metrics: ChatMetrics
    pipeline: ChatPipeline
    model: str | None = None
