"""One place to build Groq chat models, with retry on rate limits.

API key: the app passes each user's own key with `use_api_key(...)`. It lives only in a
context variable for that one request: it is never written to the case state, the audit
log, checkpoints or logs, and models built with it are not cached. Code that runs without
a user key (command line, evals, notebooks) uses GROQ_API_KEY from .env.

Run `python -m src.llm` to print the model ids your key can use right now.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

from src import config

_user_key: ContextVar[str | None] = ContextVar("groq_user_key", default=None)


@contextmanager
def use_api_key(key: str | None):
    """Run the agents with this key for the duration of the `with` block (one request)."""
    token = _user_key.set((key or "").strip() or None)
    try:
        yield
    finally:
        _user_key.reset(token)


def _reasoning_effort(model: str) -> str | None:
    """Lowest thinking level each model family accepts. Less thinking = faster, fewer tokens."""
    m = model.lower()
    if "qwen" in m:
        return "none"   # qwen can switch thinking off fully
    if "gpt-oss" in m:
        return "low"    # gpt-oss accepts low / medium / high only
    return None


def _build(model: str, temperature: float, max_retries: int, timeout: int, api_key: str):
    from langchain_groq import ChatGroq

    kwargs = dict(model=model, temperature=temperature, api_key=api_key,
                  max_retries=max_retries,  # backs off and retries on 429 / timeouts
                  timeout=timeout)
    effort = _reasoning_effort(model)
    if effort:
        try:
            return ChatGroq(**kwargs, reasoning_effort=effort)
        except Exception:  # older langchain-groq without the field
            return ChatGroq(**kwargs, model_kwargs={"reasoning_effort": effort})
    return ChatGroq(**kwargs)


@lru_cache(maxsize=8)
def _cached_server_model(model: str, temperature: float, max_retries: int, timeout: int):
    return _build(model, temperature, max_retries, timeout, config.require_api_key())


def get_llm(model: str, temperature: float = config.LLM_TEMPERATURE, max_retries: int = config.LLM_MAX_RETRIES,
            timeout: int = 60):
    key = _user_key.get()
    if key:  # a user's own key: build fresh, never cache it in the server process
        return _build(model, temperature, max_retries, timeout, key)
    return _cached_server_model(model, temperature, max_retries, timeout)


def check_key(key: str) -> tuple[bool, str]:
    """Ask Groq whether a key works (lists models; uses no chat quota)."""
    from groq import Groq

    try:
        n = len(Groq(api_key=key.strip(), timeout=15).models.list().data)
        return True, f"Key works: {n} models available."
    except Exception as e:
        msg = str(e)
        if "401" in msg or "invalid_api_key" in msg.lower():
            return False, "Groq rejected this key. Check it and try again."
        return False, f"Could not check the key: {msg[:120]}"


def is_fatal_api_error(err: Exception | str) -> bool:
    """Errors that retrying will not fix (wrong model name, bad key)."""
    s = str(err).lower()
    return any(k in s for k in ("model_not_found", "does not exist", "invalid_api_key", "401"))


if __name__ == "__main__":
    from groq import Groq

    client = Groq(api_key=config.require_api_key())
    for m in sorted(client.models.list().data, key=lambda m: m.id):
        print(m.id)
