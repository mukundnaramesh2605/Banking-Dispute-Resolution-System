"""Policy Agent (agentic RAG).

Loop:  search -> LLM checks if the chunks answer the question
       -> if not, LLM rewrites the question and searches again (max 2 retries)
       -> if still not covered, say so and send the case to a human.
Every attempt is kept for the Agent Trace page.
"""
from __future__ import annotations

import json
from typing import Optional

from pydantic import BaseModel, Field

from src import config
from src.vision import parse_model_json


class Attempt(BaseModel):
    query: str
    files: list[str]
    sufficient: bool
    reason: str


class PolicyResult(BaseModel):
    covered: bool
    answer: str = ""
    sources: list[str] = Field(default_factory=list)       # policy file names used
    rules: list[str] = Field(default_factory=list)          # e.g. ["DC-1.3", "HV-1.1"]
    chunks: list[dict] = Field(default_factory=list)        # retrieved text, for the trace
    attempts: list[Attempt] = Field(default_factory=list)
    needs_human: bool = False
    error: Optional[str] = None


JUDGE_PROMPT = """You check bank dispute policy text for a support agent.
Question: {question}

Policy excerpts (file name in brackets):
{context}

Decide if these excerpts DIRECTLY answer the question. Topics like ATM cash, UPI transfers,
credit card interest, cheques or account closing are NOT covered by card dispute policies.
Return ONLY JSON:
{{"sufficient": true or false,
  "reason": "one short sentence",
  "answer": "if sufficient: the answer in 1-3 simple sentences, quoting rule numbers like DC-1.3; else empty",
  "files": ["only the file names you actually used"],
  "rules": ["rule numbers you used"]}}"""

REWRITE_PROMPT = """A search of bank card dispute policies did not find a good answer.
Original question: {question}
Why the last search failed: {reason}
Write ONE better search query using words a policy document would use
(for example: duplicate charge, unauthorized transaction, refund timeline, merchant contacted).
Return ONLY JSON: {{"query": "..."}}"""


def _format(chunks: list[dict]) -> str:
    return "\n\n".join(f"[{c['file']}]\n{c['text']}" for c in chunks)


def _ask(llm, prompt: str) -> dict:
    return parse_model_json(llm.invoke(prompt).content)


def answer_policy(question: str, retriever=None, llm=None, k: int = config.TOP_K,
                  max_retries: int = config.MAX_RAG_RETRIES) -> PolicyResult:
    question = (question or "").strip()
    if not question:
        return PolicyResult(covered=False, needs_human=True, error="Empty question")

    if retriever is None:
        from src.rag import get_retriever
        retriever = get_retriever()
    if llm is None:
        from src.llm import get_llm
        llm = get_llm(config.POLICY_MODEL).bind(response_format={"type": "json_object"})

    query, attempts, all_chunks = question, [], []
    try:
        for attempt in range(max_retries + 1):
            chunks = retriever.search(query, k=k)
            all_chunks = chunks
            verdict = _ask(llm, JUDGE_PROMPT.format(question=question, context=_format(chunks)))
            ok = bool(verdict.get("sufficient"))
            attempts.append(Attempt(query=query, files=[c["file"] for c in chunks], sufficient=ok,
                                    reason=str(verdict.get("reason", ""))))
            if ok:
                retrieved = {c["file"] for c in chunks}
                files = [f for f in verdict.get("files", []) if f in retrieved] or [chunks[0]["file"]]
                return PolicyResult(covered=True, answer=verdict.get("answer", ""), sources=files,
                                    rules=list(verdict.get("rules", [])), chunks=chunks, attempts=attempts)
            if attempt < max_retries:
                query = _ask(llm, REWRITE_PROMPT.format(question=question, reason=verdict.get("reason", ""))
                             ).get("query") or question
    except Exception as e:  # rate limit after retries, bad JSON, missing index...
        return PolicyResult(covered=False, needs_human=True, chunks=all_chunks, attempts=attempts,
                            error=f"Policy search failed: {e}")

    return PolicyResult(
        covered=False, needs_human=True, chunks=all_chunks, attempts=attempts,
        answer="The dispute policy does not cover this question, so a human will review it.",
    )


CATEGORY_WORDS = {
    "duplicate": "duplicate charge, charged twice",
    "fraud": "unauthorized fraud card transaction",
    "wrong_amount": "wrong amount charged",
    "not_received": "goods or service not received",
}


def policy_for_case(category: str, message: str, summary: str = "", retriever=None, llm=None) -> PolicyResult:
    """Agentic policy search on the customer's own complaint. For a known card-dispute
    category, if the search is weak, fall back to that category's policy file plus HV-1."""
    from src.supervisor import CATEGORY_POLICY

    if category not in CATEGORY_WORDS:
        return answer_policy(message, retriever=retriever, llm=llm)
    res = answer_policy(f"{CATEGORY_WORDS[category]}: {summary or message}", retriever=retriever, llm=llm)
    if res.covered:
        return res
    if retriever is None:
        from src.rag import get_retriever
        retriever = get_retriever()
    chunks = retriever.file_chunks(CATEGORY_POLICY[category]) + retriever.file_chunks("high_value_and_repeat_cases.pdf")
    return PolicyResult(covered=True, answer="Loaded the category policy directly (search was weak).",
                        sources=[CATEGORY_POLICY[category]], chunks=chunks, attempts=res.attempts, error=res.error)


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "What counts as a duplicate charge?"
    print(json.dumps(answer_policy(q).model_dump(exclude={"chunks"}), indent=2))
