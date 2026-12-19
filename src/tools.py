"""Bank lookup tools for the Investigator Agent.

Each tool is a plain Python function (easy to unit test) that returns a JSON-friendly dict.
`get_langchain_tools()` wraps them for LLM tool calling. The docstrings are what the LLM
reads to decide which tool to call, so keep them clear and specific.
"""
from __future__ import annotations

import sqlite3
from datetime import date, datetime, timedelta
from functools import lru_cache

from src import config


# ---------- DB helpers ----------
@lru_cache(maxsize=1)
def _conn() -> sqlite3.Connection:
    """One read-only connection, opened once. Safe to share with Streamlit."""
    if not config.DB_PATH.exists():
        raise FileNotFoundError(f"Bank database not found at {config.DB_PATH}")
    uri = f"file:{config.DB_PATH.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _rows(sql: str, params: tuple = ()) -> list[dict]:
    return [dict(r) for r in _conn().execute(sql, params).fetchall()]


def _clean_id(value: str | None) -> str:
    return (value or "").strip().upper()


def _clean_date(value: str | None) -> str | None:
    """Accept '2026-11-20' or '20/11/2026'. Return ISO date or None."""
    if not value:
        return None
    value = value.strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(value, fmt).date().isoformat()
        except ValueError:
            continue
    return None


# ---------- Tool 1 ----------
def get_transaction(txn_id: str) -> dict:
    """Look up one card transaction by its transaction ID (for example 'T0934').
    Returns the customer, merchant, amount, date, country and whether the card was present.
    Use this first whenever the complaint or the proof image gives a transaction ID."""
    tid = _clean_id(txn_id)
    rows = _rows("SELECT * FROM transactions WHERE txn_id = ?", (tid,))
    if not rows:
        return {"found": False, "txn_id": tid, "note": "No transaction with this ID exists."}
    return {"found": True, **rows[0]}


# ---------- Tool 2 ----------
def search_transactions(
    customer_id: str,
    merchant: str | None = None,
    amount: float | None = None,
    date: str | None = None,
) -> dict:
    """Search a customer's transactions when the transaction ID is missing or wrong.
    Filter by merchant name (case does not matter), exact amount and/or date (YYYY-MM-DD).
    Each result shows `repeats_monthly`, which is true for subscription-like charges
    (same merchant and amount in 3 or more different months)."""
    cid = _clean_id(customer_id)
    sql, params = "SELECT * FROM transactions WHERE customer_id = ?", [cid]
    if merchant:
        sql += " AND LOWER(merchant) = LOWER(?)"
        params.append(merchant.strip())
    if amount is not None:
        sql += " AND amount = ?"
        params.append(float(amount))
    iso = _clean_date(date)
    if iso:
        sql += " AND date = ?"
        params.append(iso)
    sql += " ORDER BY date DESC LIMIT ?"
    params.append(config.MAX_TOOL_ROWS)
    rows = _rows(sql, tuple(params))

    for r in rows:
        months = _rows(
            "SELECT COUNT(DISTINCT substr(date,1,7)) AS m FROM transactions "
            "WHERE customer_id = ? AND merchant = ? AND amount = ?",
            (cid, r["merchant"], r["amount"]),
        )[0]["m"]
        r["repeats_monthly"] = months >= 3
    return {"customer_id": cid, "count": len(rows), "transactions": rows}


# ---------- Tool 3 ----------
def find_duplicate_charges(customer_id: str, merchant: str | None = None) -> dict:
    """Find duplicate charges for a customer: two or more transactions with the same
    merchant, same amount and same date (policy DC-1.1). Payments on different dates,
    such as monthly subscriptions, are NOT duplicates. Optionally limit to one merchant."""
    cid = _clean_id(customer_id)
    sql = (
        "SELECT merchant, amount, date, COUNT(*) AS times, GROUP_CONCAT(txn_id) AS txn_ids "
        "FROM transactions WHERE customer_id = ?"
    )
    params = [cid]
    if merchant:
        sql += " AND LOWER(merchant) = LOWER(?)"
        params.append(merchant.strip())
    sql += " GROUP BY merchant, amount, date HAVING COUNT(*) > 1 ORDER BY date DESC"
    groups = _rows(sql, tuple(params))
    for g in groups:
        g["txn_ids"] = sorted(g["txn_ids"].split(","))
    return {"customer_id": cid, "duplicates_found": bool(groups), "duplicates": groups}


# ---------- Tool 4 ----------
def get_customer_history(customer_id: str, as_of: str | None = None) -> dict:
    """Get a customer's profile and past disputes: total disputes, disputes and rejected
    disputes in the last 12 months, and whether they are a repeat disputer (3 or more
    rejected in 12 months, policy HV-1.3, which means escalate)."""
    cid = _clean_id(customer_id)
    profile = _rows("SELECT * FROM customers WHERE customer_id = ?", (cid,))
    if not profile:
        return {"found": False, "customer_id": cid, "note": "No customer with this ID exists."}

    ref = date.fromisoformat(_clean_date(as_of) or config.today())
    since = (ref - timedelta(days=config.REPEAT_WINDOW_DAYS)).isoformat()
    disputes = _rows(
        "SELECT dispute_id, txn_id, dispute_date, reason, outcome FROM disputes "
        "WHERE customer_id = ? ORDER BY dispute_date DESC",
        (cid,),
    )
    recent = [d for d in disputes if since <= d["dispute_date"] <= ref.isoformat()]
    rejected_recent = sum(1 for d in recent if d["outcome"] == "rejected")
    return {
        "found": True,
        **profile[0],
        "total_disputes": len(disputes),
        "approved": sum(d["outcome"] == "approved" for d in disputes),
        "rejected": sum(d["outcome"] == "rejected" for d in disputes),
        "disputes_last_12_months": len(recent),
        "rejected_last_12_months": rejected_recent,
        "is_repeat_disputer": rejected_recent >= config.REPEAT_REJECTED_LIMIT,
        "recent_disputes": disputes[:5],
    }


# ---------- Tool 5 ----------
def check_merchant(merchant: str) -> dict:
    """Check a merchant's category and trust level: 'trusted', 'unknown' or 'risky'.
    A merchant missing from the bank's list is reported as 'not_listed' and should be
    treated with the same caution as 'unknown'."""
    name = (merchant or "").strip()
    rows = _rows("SELECT * FROM merchants WHERE LOWER(merchant) = LOWER(?)", (name,))
    if not rows:
        return {"found": False, "merchant": name, "trust_level": "not_listed"}
    return {"found": True, **rows[0]}


ALL_TOOLS = [
    get_transaction,
    search_transactions,
    find_duplicate_charges,
    get_customer_history,
    check_merchant,
]


def get_langchain_tools():
    """Wrap the functions as LangChain tools for `llm.bind_tools(...)`."""
    from langchain_core.tools import tool

    return [tool(f) for f in ALL_TOOLS]
