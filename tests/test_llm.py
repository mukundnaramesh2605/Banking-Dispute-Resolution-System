"""The user's own Groq key: reaches every agent, is never stored, never leaks between requests."""
import json

import pytest
from langgraph.checkpoint.memory import MemorySaver

from src import config, graph, llm
from src.investigator import Facts, Investigation
from src.policy_agent import PolicyResult
from src.risk import RiskResult
from src.supervisor import Classification

USER_KEY = "gsk_test_user_key_123"


def test_user_key_is_used_and_not_cached(monkeypatch):
    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_server_key")
    with llm.use_api_key(USER_KEY):
        a = llm.get_llm(config.SMALL_MODEL)
        b = llm.get_llm(config.SMALL_MODEL)
    assert a.groq_api_key.get_secret_value() == USER_KEY
    assert a is not b                       # built fresh per request, not kept in the server's cache
    assert llm._user_key.get() is None      # gone after the request


def test_without_user_key_the_server_key_is_used(monkeypatch):
    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_server_key")
    llm._cached_server_model.cache_clear()
    assert llm.get_llm(config.SMALL_MODEL).groq_api_key.get_secret_value() == "gsk_server_key"


def test_blank_key_counts_as_no_key():
    with llm.use_api_key("   "):
        assert llm._user_key.get() is None


@pytest.fixture
def recording_app(tmp_path, monkeypatch):
    """Graph whose agent steps record which key they would call Groq with."""
    monkeypatch.setattr(config, "AUDIT_DB", tmp_path / "audit.db")
    seen = []

    def note(name):
        seen.append((name, llm._user_key.get()))

    d = graph.DEPS
    monkeypatch.setattr(d, "check_input", lambda m: note("guard") or {"flagged": False, "score": 0.0, "rule_hits": [],
                                                                        "source": "t", "reason": ""})
    monkeypatch.setattr(d, "classify", lambda m: note("classify") or Classification(category="fraud"))
    monkeypatch.setattr(d, "investigate", lambda *a: note("investigate") or Investigation(
        facts=Facts(customer_found=True, txn_identified=True, amount=45000.0, txn={"txn_id": "T0957"}), tool_calls=[]))
    monkeypatch.setattr(d, "policy", lambda *a: note("policy") or PolicyResult(covered=True))
    monkeypatch.setattr(d, "assess", lambda *a, **k: note("risk") or RiskResult(
        decision="escalate", confidence=0.9, reason="r", policy_files=[]))
    monkeypatch.setattr(d, "write_reply", lambda *a, **k: note("reply") or {"text": "x", "source": "llm", "note": ""})
    return graph.build_graph(MemorySaver()), seen


def test_key_reaches_every_agent_and_is_never_stored(recording_app):
    from src import audit

    app, seen = recording_app
    with llm.use_api_key(USER_KEY):
        res = graph.start_case("C014", "Nova Gadgets 45000 not me", app=app)
    assert res["status"] == "waiting_human"
    with llm.use_api_key(USER_KEY):
        graph.resume_case(res["case_id"], "reject", reviewer="t", app=app)

    assert {n for n, _ in seen} == {"guard", "classify", "investigate", "policy", "risk", "reply"}
    assert all(k == USER_KEY for _, k in seen)                               # every agent got this tab's key
    assert USER_KEY not in json.dumps(app.get_state({"configurable": {"thread_id": res["case_id"]}}).values, default=str)
    assert USER_KEY not in json.dumps(audit.get_case(res["case_id"]), default=str)   # not in the audit log
    assert llm._user_key.get() is None


def test_two_users_keys_do_not_mix(recording_app):
    app, seen = recording_app
    with llm.use_api_key("gsk_user_A"):
        graph.start_case("C014", "a", app=app)
    with llm.use_api_key("gsk_user_B"):
        graph.start_case("C014", "b", app=app)
    keys = [k for _, k in seen]
    half = len(keys) // 2
    assert set(keys[:half]) == {"gsk_user_A"} and set(keys[half:]) == {"gsk_user_B"}
