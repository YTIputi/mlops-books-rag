import logging
import time

from .config import settings
from .llm import chat
from .metrics import record_rag_invocation, record_rag_stage
from .retriever import search

log = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a literary assistant answering questions about classic English novels. "
    "Use ONLY the provided book excerpts to answer. "
    "If the answer cannot be derived from the excerpts, say so explicitly. "
    "When you cite information, mention the book title in parentheses."
)

USER_PROMPT_TEMPLATE = """Answer the following question using the excerpts below.

EXCERPTS:
{context}

QUESTION: {question}

ANSWER:"""


def _format_context(hits: list[dict], max_chars_per_chunk: int = 400) -> str:
    parts = []
    for i, h in enumerate(hits, 1):
        text = h["text"]
        if len(text) > max_chars_per_chunk:
            text = text[:max_chars_per_chunk] + "..."
        parts.append(
            f"[{i}] From '{h['title']}' by {h['author']} (chunk #{h['chunk_idx']}):\n{text}"
        )
    return "\n\n".join(parts)


async def answer(
    query: str,
    top_k: int | None = None,
    use_reranker: bool | None = None,
) -> dict:
    """
    Three-stage RAG pipeline.

    top_k:
      - If reranker is OFF: passed directly to retriever (top-k from Qdrant)
      - If reranker is ON:  used as `top_k_after_rerank` (final number for LLM).
                            Retrieval depth = settings.rerank_top_n.

    Returns: { answer, sources, metrics: {retrieval_ms, reranker_ms, llm_ms, total_ms},
               model, pipeline: { used_reranker, retrieval_n, rerank_to_k } }
    """
    t_total = time.time()
    use_reranker = settings.enable_reranker if use_reranker is None else use_reranker

    if use_reranker:
        retrieval_n = settings.rerank_top_n
        final_k = top_k if top_k is not None else settings.rerank_top_k
    else:
        retrieval_n = top_k if top_k is not None else settings.rerank_top_k
        final_k = retrieval_n

    t0 = time.time()
    hits = search(query, top_k=retrieval_n)
    retrieval_ms = (time.time() - t0) * 1000.0
    record_rag_stage("retrieval", retrieval_ms / 1000.0)
    record_rag_invocation(use_reranker)

    if not hits:
        return {
            "answer": "No relevant excerpts found in the indexed books.",
            "sources": [],
            "metrics": {"retrieval_ms": round(retrieval_ms, 1),
                        "reranker_ms": 0.0, "llm_ms": 0.0,
                        "total_ms": round((time.time() - t_total) * 1000.0, 1)},
            "pipeline": {"used_reranker": use_reranker,
                         "retrieval_n": retrieval_n, "rerank_to_k": final_k},
        }

    reranker_ms = 0.0
    if use_reranker:
        from .reranker import rerank
        t0 = time.time()
        hits = rerank(query, hits, top_k=final_k)
        reranker_ms = (time.time() - t0) * 1000.0
        record_rag_stage("reranker", reranker_ms / 1000.0)
    else:
        hits = hits[:final_k]

    context = _format_context(hits)
    prompt = USER_PROMPT_TEMPLATE.format(context=context, question=query)
    llm_response = await chat(system=SYSTEM_PROMPT, user=prompt)
    record_rag_stage("llm", llm_response["latency_ms"] / 1000.0)

    return {
        "answer": llm_response["content"],
        "sources": [
            {
                "title": h["title"],
                "author": h["author"],
                "chunk_idx": h["chunk_idx"],
                "score": h["score"],
                "rerank_score": h.get("rerank_score"),
            }
            for h in hits
        ],
        "metrics": {
            "retrieval_ms": round(retrieval_ms, 1),
            "reranker_ms": round(reranker_ms, 1),
            "llm_ms": round(llm_response["latency_ms"], 1),
            "total_ms": round((time.time() - t_total) * 1000.0, 1),
        },
        "model": llm_response["model"],
        "pipeline": {
            "used_reranker": use_reranker,
            "retrieval_n": retrieval_n,
            "rerank_to_k": final_k,
        },
    }
