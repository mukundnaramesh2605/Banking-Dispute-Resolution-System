"""Offline tests for chunking, the Chroma index and the Policy Agent loop.
A fake embedder (word hashing) replaces the real model, so no download is needed."""
import hashlib
import json

import numpy as np
import pytest

from src.policy_agent import answer_policy
from src.rag import PolicyRetriever, build_index, chunk_policies

DOCS = [
    {"file": "duplicate_charges.pdf", "title": "Policy DC-1: Charged Twice (Duplicate Charges)",
     "text": "DC-1.1 A duplicate charge means two transaction records for the same customer, the same "
             "merchant, the same amount and the same date.\nDC-1.3 If a duplicate charge is found and the "
             "amount is Rs. 10,000 or less, approve a refund of the second charge only."},
    {"file": "refund_timelines.pdf", "title": "Policy RT-1: Time Limits and Refund Timelines",
     "text": "RT-1.1 A customer must raise a dispute within 60 days of the transaction date.\n"
             "RT-1.3 An approved refund is credited within 7 working days."},
]


def fake_embed(texts):
    out = []
    for t in texts:
        v = np.zeros(256)
        for w in t.lower().replace(".", " ").split():
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1
        out.append((v / (np.linalg.norm(v) or 1)).tolist())
    return out


@pytest.fixture
def retriever(tmp_path):
    build_index("small", embedder=fake_embed, path=tmp_path, docs=DOCS)
    return PolicyRetriever("small", embedder=fake_embed, path=tmp_path)


def test_chunks_keep_file_title_and_rule_ids():
    chunks = chunk_policies(DOCS, 120, 20)
    assert len(chunks) > len(DOCS)  # small size really splits
    for c in chunks:
        assert c["file"].endswith(".pdf") and c["text"].startswith("Policy ")
    assert any("DC-1.3" in c["rules"] for c in chunks)


def test_index_saved_and_reloaded(tmp_path):
    n = build_index("small", embedder=fake_embed, path=tmp_path, docs=DOCS)
    r = PolicyRetriever("small", embedder=fake_embed, path=tmp_path)  # loads, does not rebuild
    assert r.col.count() == n


def test_search_finds_right_file(retriever):
    assert retriever.search("duplicate charge same merchant same amount")[0]["file"] == "duplicate_charges.pdf"


def test_empty_query_returns_nothing(retriever):
    assert retriever.search("   ") == []


class ScriptedLLM:
    """Returns pre-written JSON replies in order, and records the prompts."""

    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return type("Msg", (), {"content": json.dumps(self.replies.pop(0))})()


def test_answer_on_first_try(retriever):
    llm = ScriptedLLM([{"sufficient": True, "reason": "ok", "answer": "Same merchant, amount and date (DC-1.1).",
                        "files": ["duplicate_charges.pdf"], "rules": ["DC-1.1"]}])
    res = answer_policy("What counts as a duplicate charge?", retriever=retriever, llm=llm)
    assert res.covered and res.sources == ["duplicate_charges.pdf"] and len(res.attempts) == 1


def test_rewrite_then_answer(retriever):
    llm = ScriptedLLM([
        {"sufficient": False, "reason": "excerpts are about duplicates"},
        {"query": "refund credited working days"},
        {"sufficient": True, "reason": "ok", "answer": "7 working days (RT-1.3).",
         "files": ["refund_timelines.pdf"], "rules": ["RT-1.3"]},
    ])
    res = answer_policy("when do i get my money back", retriever=retriever, llm=llm)
    assert res.covered and len(res.attempts) == 2 and res.attempts[1].query == "refund credited working days"


def test_out_of_scope_stops_after_two_retries(retriever):
    no = {"sufficient": False, "reason": "ATM is not covered"}
    llm = ScriptedLLM([no, {"query": "atm cash"}, no, {"query": "atm withdrawal"}, no])
    res = answer_policy("My ATM did not give cash", retriever=retriever, llm=llm)
    assert not res.covered and res.needs_human and len(res.attempts) == 3


def test_llm_cannot_cite_a_file_it_was_not_shown(retriever):
    llm = ScriptedLLM([{"sufficient": True, "reason": "ok", "answer": "x",
                        "files": ["made_up_policy.pdf"], "rules": []}])
    res = answer_policy("duplicate charge", retriever=retriever, llm=llm)
    assert "made_up_policy.pdf" not in res.sources


def test_api_failure_goes_to_human(retriever):
    class Broken:
        def invoke(self, p):
            raise RuntimeError("429 rate limit")

    res = answer_policy("duplicate charge", retriever=retriever, llm=Broken())
    assert res.needs_human and res.error


def test_empty_question():
    assert answer_policy("  ").needs_human
