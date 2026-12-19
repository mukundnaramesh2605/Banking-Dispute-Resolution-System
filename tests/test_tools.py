"""Unit tests for the bank tools. Run with: pytest -q"""
from src import tools


# ---------- get_transaction ----------
def test_get_transaction_found():
    t = tools.get_transaction("T0001")
    assert t["found"] and t["merchant"] == "Croma" and t["amount"] == 3136.0


def test_get_transaction_messy_id():
    assert tools.get_transaction("  t0001 ")["found"]


def test_get_transaction_unknown():
    t = tools.get_transaction("T9999")
    assert t["found"] is False


def test_get_transaction_empty():
    assert tools.get_transaction("")["found"] is False


# ---------- search_transactions ----------
def test_search_by_merchant_case_insensitive():
    r = tools.search_transactions("C007", merchant="swiggy", amount=1240, date="2026-11-18")
    assert r["count"] == 2


def test_search_accepts_indian_date_format():
    r = tools.search_transactions("C001", merchant="Amazon", date="20/11/2026")
    assert r["count"] == 2


def test_search_flags_subscription():
    r = tools.search_transactions("C004", merchant="Netflix")
    assert r["count"] >= 3 and all(t["repeats_monthly"] for t in r["transactions"])


def test_search_unknown_customer_returns_empty():
    assert tools.search_transactions("C999")["count"] == 0


# ---------- find_duplicate_charges ----------
def test_duplicate_found():
    r = tools.find_duplicate_charges("C001", merchant="Amazon")
    assert r["duplicates_found"]
    assert r["duplicates"][0]["txn_ids"] == ["T0933", "T0934"]


def test_subscription_is_not_duplicate():
    r = tools.find_duplicate_charges("C004", merchant="Netflix")
    assert r["duplicates_found"] is False


# ---------- get_customer_history ----------
def test_history_repeat_disputer():
    h = tools.get_customer_history("C041", as_of="2026-12-19")
    assert h["rejected_last_12_months"] == 4 and h["is_repeat_disputer"]


def test_history_rejections_outside_window_do_not_count():
    h = tools.get_customer_history("C005", as_of="2027-06-01")
    assert h["is_repeat_disputer"] is False


def test_history_unknown_customer():
    assert tools.get_customer_history("C999")["found"] is False


# ---------- check_merchant ----------
def test_merchant_trusted():
    assert tools.check_merchant("swiggy")["trust_level"] == "trusted"


def test_merchant_not_trusted():
    assert tools.check_merchant("XYZ Global Traders")["trust_level"] in {"unknown", "risky"}


def test_merchant_not_listed():
    assert tools.check_merchant("Random Shop")["trust_level"] == "not_listed"


# ---------- all tools ----------
def test_every_tool_has_a_docstring():
    for f in tools.ALL_TOOLS:
        assert f.__doc__ and len(f.__doc__) > 40, f.__name__
