"""Test mode (DISPUTEDESK_FAKE_LLM=1): the same graph, database and policy rules, but no API calls.

Used by the Playwright UI tests so they are fast, free and give the same result every run.
- Guard: phrase rules only
- Supervisor: rule-based classifier
- Vision: true values from labels.csv, matched by the image's content (works for uploads too)
- Investigator: no LLM tool choice; the safety-net lookups find the transaction
- Policy: the category's policy file, read from the PDFs (no embedding model needed)
- Risk: policy rules decide (the fake LLM always proposes need_info)
- Reply: safe templates
"""
from __future__ import annotations

import hashlib
from functools import lru_cache

from langchain_core.messages import AIMessage

from src import config


class _QuietLLM:
    """Answers without calling any tool, so agents fall back to their rule-based parts."""

    def __init__(self, reply: str):
        self.reply = reply

    def invoke(self, *_):
        return AIMessage(content=self.reply)

    def bind_tools(self, *_):
        return self

    def bind(self, **_):
        return self


class _Down:
    def invoke(self, *_):
        raise RuntimeError("test mode: model not called")


@lru_cache(maxsize=1)
def _labels_by_hash() -> dict:
    import pandas as pd

    labels = pd.read_csv(config.IMAGE_DIR / "labels.csv", dtype=str).set_index("image_file")
    out = {}
    for name, row in labels.iterrows():
        path = config.IMAGE_DIR / name
        if path.exists():
            out[hashlib.md5(path.read_bytes()).hexdigest()] = row
    return out


def fake_extract_proof(image, filename=None, llm=None):
    from pathlib import Path

    from src.vision import ProofDetails, canonical_merchant, validate_image

    data = Path(image).read_bytes() if isinstance(image, (str, Path)) else image
    err = validate_image(data, filename or str(image))
    if err:
        return {"ok": False, "details": None, "error": err, "raw": ""}
    row = _labels_by_hash().get(hashlib.md5(data).hexdigest())
    if row is None:
        return {"ok": True, "details": ProofDetails(readable=False, notes="test mode: unknown image"), "error": None, "raw": ""}
    d = ProofDetails(**{k: row[k] for k in ("merchant", "amount", "date", "txn_id")}, image_type=row["image_type"])
    d.merchant = canonical_merchant(d.merchant)
    return {"ok": True, "details": d, "error": None, "raw": "test mode"}


@lru_cache(maxsize=1)
def _policy_chunks() -> dict:
    from src.rag import CHUNK_SIZES, chunk_policies, load_policies

    out: dict[str, list] = {}
    for c in chunk_policies(load_policies(), *CHUNK_SIZES["small"]):
        out.setdefault(c["file"], []).append({**c, "score": None})
    return out


def fake_policy(category: str, message: str, summary: str = ""):
    from src.policy_agent import PolicyResult
    from src.supervisor import CATEGORY_POLICY

    file = CATEGORY_POLICY.get(category)
    if not file:
        return PolicyResult(covered=False, needs_human=True,
                            answer="The dispute policy does not cover this question, so a human will review it.")
    chunks = _policy_chunks()[file] + _policy_chunks()["high_value_and_repeat_cases.pdf"]
    return PolicyResult(covered=True, answer="(test mode) category policy loaded", sources=[file], chunks=chunks)


def install() -> None:
    """Swap the graph's agent steps for the offline versions above."""
    from src import graph, guard
    from src.investigator import investigate
    from src.reply import template
    from src.risk import assess
    from src.supervisor import classify_by_rules

    def classify(message):
        c = classify_by_rules(message)
        c.summary = "(test mode: rule-based classification)"
        return c

    d = graph.DEPS
    d.check_input = lambda m: guard.check_input(m, llm=_Down())
    d.classify = classify
    d.extract_proof = fake_extract_proof
    d.investigate = lambda cid, m, cls, proof: investigate(cid, m, cls, proof, llm=_QuietLLM('{"txn_id": null}'))
    d.policy = fake_policy
    d.assess = lambda *a, **k: assess(*a, **k, llm=_QuietLLM(
        '{"decision": "need_info", "confidence": 0.6, "reason": "(test mode) no LLM", "policy_files": []}'))
    d.write_reply = lambda r, cat, decision=None: {"text": template(r, cat, decision), "source": "template",
                                                   "note": "test mode"}
