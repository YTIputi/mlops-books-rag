import logging

import httpx

from .config import settings

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


async def chat(
    system: str,
    user: str,
    temperature: float | None = None,
    timeout: float = 300.0,
) -> dict:
    """
    Send a chat-completion request and return:
        {
          "content": "...",
          "model": "...",
          "usage": {...},
          "latency_ms": float,
        }
    """
    payload = {
        "model": settings.llm_model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": temperature if temperature is not None else settings.rag_temperature,
    }
    headers = {"Authorization": f"Bearer {settings.llm_api_key}"}

    import time
    t0 = time.time()
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            r = await client.post(
                f"{settings.llm_base_url}/chat/completions",
                headers=headers,
                json=payload,
            )
        latency_ms = (time.time() - t0) * 1000.0

        if r.status_code != 200:
            raise LLMError(
                f"LLM returned {r.status_code}: {r.text[:500]} "
                f"(provider={settings.llm_provider}, model={settings.llm_model})"
            )

        data = r.json()
        return {
            "content": data["choices"][0]["message"]["content"],
            "model": data.get("model", settings.llm_model),
            "usage": data.get("usage", {}),
            "latency_ms": latency_ms,
        }
    except httpx.RequestError as e:
        raise LLMError(
            f"Cannot reach LLM at {settings.llm_base_url}: {e}. "
            f"If using Ollama on Mac, make sure `ollama serve` is running on the host "
            f"and the model `{settings.llm_model}` is pulled (`ollama pull {settings.llm_model}`)."
        ) from e
