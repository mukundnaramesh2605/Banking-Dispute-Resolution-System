"""Audit log: one row per case in artifacts/audit.db, with the full trace as JSON.

Saved for every case: the complaint, details read from the image, which agent worked and
in what order, every tool call, the policy sources, the decision, the reason, the reply,
and the human reviewer's choice. It is also the long-term memory of DisputeDesk's own cases.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from functools import lru_cache

import pandas as pd

from src import config

SCHEMA = """CREATE TABLE IF NOT EXISTS cases (
    case_id TEXT PRIMARY KEY,
    created_at TEXT, updated_at TEXT,
    customer_id TEXT, message TEXT, image_file TEXT,
    category TEXT, txn_id TEXT,
    agent_decision TEXT, final_decision TEXT, confidence REAL, priority TEXT,
    reason TEXT, policy_files TEXT, rules_fired TEXT,
    status TEXT,                         -- closed | waiting_human
    reviewer TEXT, reviewer_action TEXT, reviewer_note TEXT, reviewed_at TEXT,
    reply TEXT, agent_order TEXT, tool_calls INTEGER, errors TEXT,
    trace_json TEXT
)"""


def _conn(path: str | None = None) -> sqlite3.Connection:
    return _open(path or str(config.AUDIT_DB))  # read the setting at call time (tests can change it)


@lru_cache(maxsize=4)
def _open(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.execute(SCHEMA)
    conn.commit()
    return conn


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def save_case(state: dict, status: str, path: str | None = None) -> None:
    """Insert or update a case from the graph state."""
    risk = state.get("risk") or {}
    cls = state.get("classification") or {}
    inv = state.get("investigation") or {}
    facts = inv.get("facts") or {}
    review = state.get("human_review") or {}
    txn = (facts.get("txn") or {}).get("txn_id")
    row = {
        "case_id": state["case_id"], "updated_at": _now(),
        "customer_id": state.get("customer_id"), "message": state.get("message"),
        "image_file": state.get("image_name"), "category": cls.get("category"), "txn_id": txn,
        "agent_decision": risk.get("decision"),
        "final_decision": state.get("final_decision") or risk.get("decision"),
        "confidence": risk.get("confidence"), "priority": risk.get("priority"),
        "reason": risk.get("reason"), "policy_files": ", ".join(risk.get("policy_files", [])),
        "rules_fired": ", ".join(h["rule"] for h in risk.get("rules_fired", [])),
        "status": status,
        "reviewer": review.get("reviewer"), "reviewer_action": review.get("action"),
        "reviewer_note": review.get("note"), "reviewed_at": review.get("at"),
        "reply": (state.get("reply") or {}).get("text"),
        "agent_order": " > ".join(state.get("route_log", [])),
        "tool_calls": len(inv.get("tool_calls", [])),
        "errors": " | ".join(state.get("errors", [])),
        "trace_json": json.dumps(state, default=str),
    }
    conn = _conn(path)
    exists = conn.execute("SELECT 1 FROM cases WHERE case_id=?", (row["case_id"],)).fetchone()
    if exists:
        sets = ", ".join(f"{k}=?" for k in row if k != "case_id")
        conn.execute(f"UPDATE cases SET {sets} WHERE case_id=?", [*(v for k, v in row.items() if k != "case_id"), row["case_id"]])
    else:
        row["created_at"] = row["updated_at"]
        conn.execute(f"INSERT INTO cases ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})", list(row.values()))
    conn.commit()


def list_cases(category: str | None = None, decision: str | None = None, status: str | None = None,
               path: str | None = None) -> pd.DataFrame:
    sql, params = "SELECT * FROM cases WHERE 1=1", []
    for col, val in (("category", category), ("final_decision", decision), ("status", status)):
        if val:
            sql += f" AND {col}=?"
            params.append(val)
    return pd.read_sql(sql + " ORDER BY created_at DESC", _conn(path), params=params)


def get_case(case_id: str, path: str | None = None) -> dict | None:
    cur = _conn(path).execute("SELECT * FROM cases WHERE case_id=?", (case_id,))
    row = cur.fetchone()
    if not row:
        return None
    d = dict(zip([c[0] for c in cur.description], row))
    d["trace"] = json.loads(d.pop("trace_json") or "{}")
    return d


def pending_reviews(path: str | None = None) -> pd.DataFrame:
    return list_cases(status="waiting_human", path=path)


def customer_cases(customer_id: str, exclude: str | None = None, limit: int = 5,
                   path: str | None = None) -> list[dict]:
    """Long-term memory: earlier DisputeDesk cases from the same customer."""
    df = pd.read_sql(
        "SELECT case_id, created_at, category, txn_id, final_decision, status FROM cases "
        "WHERE customer_id=? AND case_id != ? ORDER BY created_at DESC LIMIT ?",
        _conn(path), params=[customer_id, exclude or "", limit])
    return df.to_dict("records")
