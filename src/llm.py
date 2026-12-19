"""One place to build Groq chat models, with retry on rate limits.

Run `python -m src.llm` to print the model ids your key can use right now.
"""
from functools import lru_cache

from src import config


def _reasoning_effort(model: str) -> str | None:
    """Lowest thinking level each model family accepts. Less thinking = faster, fewer tokens."""
    m = model.lower()
    if "qwen" in m:
        return "none"   # qwen can switch thinking off fully
    if "gpt-oss" in m:
        return "low"    # gpt-oss accepts low / medium / high only
    return None


@lru_cache(maxsize=8)
def get_llm(model: str, temperature: float = config.LLM_TEMPERATURE, max_retries: int = config.LLM_MAX_RETRIES, timeout: int = 60):
    from langchain_groq import ChatGroq

    kwargs = dict(
        model=model,
        temperature=temperature,
        api_key=config.require_api_key(),
        max_retries=max_retries,  # backs off and retries on 429 / timeouts
        timeout=timeout,
    )
    effort = _reasoning_effort(model)
    if effort:
        try:
            return ChatGroq(**kwargs, reasoning_effort=effort)
        except Exception:  # older langchain-groq without the field
            return ChatGroq(**kwargs, model_kwargs={"reasoning_effort": effort})
    return ChatGroq(**kwargs)


def is_fatal_api_error(err: Exception | str) -> bool:
    """Errors that retrying will not fix (wrong model name, bad key)."""
    s = str(err).lower()
    return any(k in s for k in ("model_not_found", "does not exist", "invalid_api_key", "401"))


if __name__ == "__main__":
    from groq import Groq

    client = Groq(api_key=config.require_api_key())
    for m in sorted(client.models.list().data, key=lambda m: m.id):
        print(m.id)
