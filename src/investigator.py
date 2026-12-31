"""Investigator Agent.

1. Agentic part: the LLM gets the five bank tools and decides which to call and in what
   order (max MAX_TOOL_CALLS). Every call is logged for the Agent Trace page.
2. Checking part: plain Python then builds a fact sheet from the database (the official
   record), compares it with the proof image, and records mismatches as evidence.
   If the LLM skipped a lookup the rules need, it is run here and logged as "auto".
"""
from __future__ import annotations

import json
import re
from datetime import date
from typing import Optional

from pydantic import BaseModel, Field

from src import config, tools
from src.supervisor import Classification
from src.vision import ProofDetails, parse_model_json

TOOL_MAP = {f.__name__: f for f in tools.ALL_TOOLS}
CONTACT_RE = re.compile(
    r"\b(contact(ed)?|call(ed)?|wrote|written|writ(e|ing) to|email(ed)?|mail(ed)?|complain(ed)? to|"
    r"spoke|asked (them|the (store|merchant|seller))|raised (a )?(ticket|complaint))\b(?! (me|us)\b)", re.I)
# "I have not contacted them yet", "didn't call the shop": the merchant was NOT contacted (GN-1.2)
NOT_CONTACTED_RE = re.compile(
    r"\b(not|never|(have|has|had|did|could)n['\u2019]?t|without)\s+((yet|even|been|able|to|tried|try|managed|manage|gotten|around)\s+)*"
    r"(contact|call|writ|wrote|email|mail|complain|sp(ea|o)k|ask|rais)\w*", re.I)


def merchant_contacted(message: str) -> bool:
    """Does the customer say they already contacted the merchant? Phrases that say they
    did not are removed first, so "I have not contacted the store" is a no."""
    return bool(CONTACT_RE.search(NOT_CONTACTED_RE.sub(" ", message or "")))


class ToolCall(BaseModel):
    tool: str
    args: dict
    result: dict
    by: str = "llm"  # "llm" = chosen by the agent, "auto" = added by the safety net


class Facts(BaseModel):
    customer_found: bool = False
    txn_identified: bool = False
    identify_note: str = ""
    txn: Optional[dict] = None
    candidates: list[str] = Field(default_factory=list)
    amount: Optional[float] = None
    merchant: Optional[str] = None
    is_foreign: bool = False
    card_present: Optional[bool] = None
    trust_level: Optional[str] = None
    duplicates_found: bool = False
    txn_in_duplicate_group: bool = False
    duplicate_txn_ids: list[str] = Field(default_factory=list)
    is_recurring: bool = False
    days_since_txn: Optional[int] = None
    disputes_12m: int = 0
    rejected_12m: int = 0
    is_repeat_disputer: bool = False
    is_frequent_disputer: bool = False
    image_provided: bool = False
    image_txn_not_found: bool = False
    image_mismatches: list[str] = Field(default_factory=list)
    proof_amount: Optional[float] = None
    merchant_contacted: bool = False
    expected_delivery: Optional[str] = None      # stated by the customer (GN-1.1)
    days_since_expected_delivery: Optional[int] = None
    evidence: list[str] = Field(default_factory=list)


class Investigation(BaseModel):
    facts: Facts
    tool_calls: list[ToolCall]
    llm_summary: str = ""
    error: Optional[str] = None


SYSTEM = """You are the Investigator in a bank dispute team. Use the tools to find the exact
transaction the customer is complaining about and to collect evidence.
- Customer ID is always known. Never invent a transaction ID.
- If you have a transaction ID, use get_transaction. If not, use search_transactions with the
  merchant, amount and/or date from the complaint or the proof image.
- For "charged twice" complaints, call find_duplicate_charges.
- Call check_merchant and get_customer_history.
- Save requests: call several tools in the SAME step whenever you can.
- If a search returns more than one possible transaction and the complaint does not say which
  one, do NOT pick one: submit txn_id null.
You may call at most {max_calls} lookup tools. When you are done, call submit_findings with the
transaction ID you identified (or null) and a one-sentence summary. Always finish with submit_findings."""


def submit_findings(txn_id: Optional[str] = None, summary: str = "") -> dict:
    """Call this ONCE when the investigation is finished. txn_id: the transaction the customer is
    complaining about, or null if it could not be identified. summary: one sentence of what you found."""
    return {"txn_id": txn_id, "summary": summary}


def _recover_failed_generation(err: Exception) -> Optional[dict]:
    """Groq returns 'tool_use_failed' with the model's raw output when it calls a tool badly
    (e.g. a tool named 'JSON'). Pull the findings out of that raw output instead of losing them."""
    text = str(err)
    if "tool_use_failed" not in text:
        return None
    m = re.search(r"'failed_generation':\s*'(.*)'\s*\}\s*\}?\s*$", text, re.S)
    raw = m.group(1) if m else text
    try:
        data = parse_model_json(raw.replace("\\'", "'"))
    except Exception:
        return None
    args = data.get("arguments", data)
    return args if isinstance(args, dict) and ("txn_id" in args or "summary" in args) else None


def _run_tool(name: str, args: dict, customer_id: str) -> dict:
    fn = TOOL_MAP.get(name)
    if fn is None:
        return {"error": f"Unknown tool {name}"}
    if "customer_id" in fn.__code__.co_varnames:
        args = {**args, "customer_id": customer_id}  # the agent may only look at this customer
    try:
        return fn(**args)
    except Exception as e:  # bad arguments from the LLM
        return {"error": f"{type(e).__name__}: {e}"}


def run_agent_loop(customer_id: str, message: str, hints: dict, llm=None,
                   max_calls: int = config.MAX_TOOL_CALLS) -> tuple[list[ToolCall], str, Optional[str]]:
    """The agentic part: the LLM picks tools until it calls submit_findings or hits the limit.
    Returns (tool calls, findings JSON, error). Calls made before an error are kept."""
    from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
    from langchain_core.tools import tool as as_tool

    if llm is None:
        from src.llm import get_llm
        llm = get_llm(config.INVESTIGATOR_MODEL).bind_tools(tools.get_langchain_tools() + [as_tool(submit_findings)])

    msgs = [SystemMessage(SYSTEM.format(max_calls=max_calls)),
            HumanMessage(f"Customer ID: {customer_id}\nComplaint: {message}\n"
                         f"Details already extracted: {json.dumps(hints, default=str)}")]
    calls: list[ToolCall] = []
    for _ in range(max_calls + 2):
        try:
            ai = llm.invoke(msgs)
        except Exception as e:
            found = _recover_failed_generation(e)
            if found is not None:
                return calls, json.dumps(found), None
            return calls, "", f"Investigator LLM step failed after {len(calls)} tool calls: {str(e)[:200]}"
        msgs.append(ai)
        if not getattr(ai, "tool_calls", None):
            return calls, ai.content or "", None          # model answered in plain text
        for tc in ai.tool_calls:
            args = dict(tc.get("args") or {})
            if tc["name"] == "submit_findings":
                return calls, json.dumps(submit_findings(**{k: args.get(k) for k in ("txn_id", "summary") if k in args})), None
            if len(calls) >= max_calls:
                result = {"error": "Tool call limit reached. Call submit_findings now."}
            else:
                result = _run_tool(tc["name"], args, customer_id)
                calls.append(ToolCall(tool=tc["name"], args=args, result=result))
                print(f"  [tool {len(calls)}] {tc['name']}({args}) -> {str(result)[:90]}", flush=True)
            msgs.append(ToolMessage(content=json.dumps(result, default=str)[:3000], tool_call_id=tc["id"]))
        if len(calls) >= max_calls:
            return calls, "", None
    return calls, "", None


# ---------- checking part (plain Python) ----------
def _auto(calls: list[ToolCall], name: str, cust: str, **args) -> dict:
    """Reuse a result the LLM already fetched, else run the tool and log it as 'auto'."""
    keys = set(args) - {"customer_id"}
    for c in calls:
        same_keys = set(c.args) - {"customer_id"} == keys
        if c.tool == name and same_keys and all(str(c.args.get(k, "")).lower() == str(v).lower() for k, v in args.items()):
            return c.result
    result = _run_tool(name, args, cust)
    calls.append(ToolCall(tool=name, args=args, result=result, by="auto"))
    return result


def _backed_by_search(tid: str, calls: list[ToolCall], category: str) -> bool:
    """The LLM's pick only counts if one of ITS searches found exactly that one transaction
    (or, for duplicates, that duplicate pair). Stops it from guessing among several matches."""
    for c in calls:
        if c.by != "llm":
            continue
        if c.tool == "search_transactions":
            ids = {t["txn_id"] for t in c.result.get("transactions", [])}
            if ids == {tid}:
                return True
        if c.tool == "find_duplicate_charges" and category == "duplicate":
            if any(tid in g["txn_ids"] for g in c.result.get("duplicates", [])):
                return True
        if c.tool == "get_transaction" and str(c.args.get("txn_id", "")).upper() == tid:
            return False  # looking a guess up does not make it the right one
    return False


def _search_ladder(customer_id: str, category: str, merchant, amount, day, calls) -> tuple[list[dict], list[str]]:
    """Search with all details; if nothing matches, relax one detail at a time.
    (Customers often give a delivery date or the 'correct' price instead of the charge.)"""
    full = {k: v for k, v in (("merchant", merchant), ("amount", amount), ("date", day)) if v is not None}
    tries = [full]
    if "date" in full and len(full) > 1:
        tries.append({k: v for k, v in full.items() if k != "date"})
    if "amount" in full and len(full) > 1:
        tries.append({k: v for k, v in full.items() if k != "amount"})
    for args in tries:
        if not args:
            continue
        found = _auto(calls, "search_transactions", customer_id, **args).get("transactions", [])
        if found:
            return found, list(args)
    return [], list(full)


def _identify(customer_id: str, cls: Classification, proof: Optional[ProofDetails],
              llm_txn: Optional[str], calls: list[ToolCall], f: Facts) -> None:
    def use(tid, note) -> bool:
        t = _auto(calls, "get_transaction", customer_id, txn_id=tid)
        if not t.get("found"):
            return False
        if t["customer_id"] != customer_id:
            f.evidence.append(f"{tid} belongs to another customer, so it was not used.")
            return False
        f.txn, f.identify_note = t, note
        return True

    # 1. IDs the customer gave: typed in the complaint, or printed on the proof image
    if cls.txn_id and use(cls.txn_id, "Found by the transaction ID in the complaint."):
        return
    if proof and proof.txn_id:
        if use(proof.txn_id, "Found by the transaction ID on the proof image."):
            return
        if not _auto(calls, "get_transaction", customer_id, txn_id=proof.txn_id).get("found"):
            f.image_txn_not_found = True
            f.evidence.append(f"The transaction ID {proof.txn_id} in the image is not in our records (RI-1.8).")

    # 2. search by merchant / amount / date from the complaint, then from the image
    for source, merchant, amount, day in (
        ("complaint", cls.merchant, cls.amount, cls.date),
        ("image", proof.merchant if proof else None, proof.amount if proof else None, proof.date if proof else None),
    ):
        if not any(v is not None for v in (merchant, amount, day)):
            continue
        found, used = _search_ladder(customer_id, cls.category, merchant, amount, day, calls)
        if cls.category == "duplicate" and len(found) > 2:  # keep only same-day, same-amount pairs
            from collections import Counter
            key = lambda t: (t["merchant"], t["amount"], t["date"])
            pairs = [k for k, n in Counter(map(key, found)).items() if n >= 2]
            if len(pairs) == 1:
                found = [t for t in found if key(t) == pairs[0]]
        ids = sorted({t["txn_id"] for t in found})
        same = len({(t["merchant"], t["amount"], t["date"]) for t in found}) == 1
        if len(ids) == 1 or (len(ids) == 2 and same and cls.category == "duplicate"):
            f.txn = sorted(found, key=lambda t: t["txn_id"])[-1]  # duplicates: the second charge (DC-1.3)
            f.identify_note = f"Found by searching {', '.join(used)} from the {source}."
            return
        if len(ids) > 1:
            f.candidates = ids
            f.identify_note = f"{len(ids)} transactions match, the customer must say which one (RI-1.3)."
            return

    # 3. the Investigator's own pick, only if its search found exactly that transaction
    if llm_txn:
        tid = str(llm_txn).strip().upper()
        if _backed_by_search(tid, calls, cls.category):
            if use(tid, "Found by the Investigator's search (single match)."):
                return
        else:
            f.evidence.append(f"The Investigator suggested {tid}, but its search did not single it out, so it was not used.")
    if not f.identify_note:
        f.identify_note = "Not enough details to identify the transaction (RI-1.2)."


DELIVERY_RE = re.compile(
    r"(?:expected|delivery|deliver(?:ed)?|arriv(?:e|al)|due|eta)[^.]{0,30}?"
    r"(?:on|by|for|date (?:is|was)|was|is)?\s*(\d{1,2})(?:st|nd|rd|th)?\s+"
    r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*", re.I)


def expected_delivery_date(message: str) -> Optional[str]:
    """'Delivery is expected on 16 December' -> '2026-12-16' (GN-1.1 needs 7 days after it)."""
    from src.supervisor import MONTHS
    m = DELIVERY_RE.search(message or "")
    if not m:
        return None
    return config.resolve_date(int(m.group(1)), MONTHS[m.group(2).lower()[:3]], future_ok=True)


def build_facts(customer_id: str, message: str, cls: Classification, proof: Optional[ProofDetails],
                calls: list[ToolCall], llm_txn: Optional[str] = None) -> Facts:
    f = Facts(image_provided=proof is not None, merchant_contacted=merchant_contacted(message))
    if cls.category == "not_received" and (exp := expected_delivery_date(message)):
        f.expected_delivery = exp
        f.days_since_expected_delivery = (date.fromisoformat(config.today()) - date.fromisoformat(exp)).days
        if f.days_since_expected_delivery < 0:
            f.evidence.append(f"Expected delivery is {exp}, which has not passed yet (GN-1.1 needs 7 days after it).")
        elif f.days_since_expected_delivery < 7:
            f.evidence.append(f"Expected delivery was {exp}, only {f.days_since_expected_delivery} day(s) ago (GN-1.1 needs 7).")
    hist = _auto(calls, "get_customer_history", customer_id, customer_id=customer_id)
    f.customer_found = bool(hist.get("found"))
    if f.customer_found:
        f.disputes_12m = hist["disputes_last_12_months"]
        f.rejected_12m = hist["rejected_last_12_months"]
        f.is_repeat_disputer = hist["is_repeat_disputer"]
        f.is_frequent_disputer = f.disputes_12m >= config.FREQUENT_DISPUTES_12M
        if f.is_frequent_disputer:
            f.evidence.append(f"Customer raised {f.disputes_12m} disputes in the last 12 months.")
        if f.is_repeat_disputer:
            f.evidence.append(f"Customer has {f.rejected_12m} rejected disputes in 12 months (HV-1.3).")
    else:
        f.evidence.append(f"Customer {customer_id} was not found.")
        return f

    if cls.category == "other":
        return f

    _identify(customer_id, cls, proof, llm_txn, calls, f)
    if not f.txn:
        return f

    t = f.txn
    f.txn_identified = True
    f.amount, f.merchant = t["amount"], t["merchant"]
    f.is_foreign = t["country"] != "India"
    f.card_present = t["card_present"] == "yes"
    f.days_since_txn = (date.fromisoformat(config.today()) - date.fromisoformat(t["date"])).days
    f.trust_level = _auto(calls, "check_merchant", customer_id, merchant=t["merchant"]).get("trust_level")

    dup = _auto(calls, "find_duplicate_charges", customer_id, customer_id=customer_id, merchant=t["merchant"])
    for g in dup.get("duplicates", []):
        if t["txn_id"] in g["txn_ids"]:
            f.duplicates_found, f.txn_in_duplicate_group, f.duplicate_txn_ids = True, True, g["txn_ids"]
            if cls.category == "duplicate" and t["txn_id"] != g["txn_ids"][-1]:  # refund the second charge (DC-1.3)
                f.txn = t = _auto(calls, "get_transaction", customer_id, txn_id=g["txn_ids"][-1])
            f.evidence.append(f"Duplicate confirmed: {', '.join(g['txn_ids'])} on {g['date']} for Rs. {g['amount']:,.0f}.")

    earlier = tools._rows(
        "SELECT COUNT(DISTINCT date) n FROM transactions WHERE customer_id=? AND merchant=? AND amount=? AND date<?",
        (customer_id, t["merchant"], t["amount"], t["date"]))[0]["n"]
    f.is_recurring = earlier >= 2  # FD-1.3
    if f.is_recurring:
        f.evidence.append(f"Recurring charge: same merchant and amount on {earlier} earlier dates (FD-1.3).")
    if f.is_foreign:
        f.evidence.append(f"Foreign payment: {t['merchant']}, {t['country']}, card present: {t['card_present']} (FP-1.4).")
    if f.trust_level != "trusted":
        f.evidence.append(f"Merchant trust level: {f.trust_level}.")

    if proof:  # compare the image with the official record (RI-1.7, WA-1.6)
        f.proof_amount = proof.amount
        if proof.amount is not None and abs(proof.amount - t["amount"]) > 0.5:
            f.image_mismatches.append(f"amount: image Rs. {proof.amount:,.0f} vs record Rs. {t['amount']:,.0f}")
        if proof.date and proof.date != t["date"]:
            f.image_mismatches.append(f"date: image {proof.date} vs record {t['date']}")
        if proof.merchant and proof.merchant.lower() != t["merchant"].lower():
            f.image_mismatches.append(f"merchant: image {proof.merchant} vs record {t['merchant']}")
        for m in f.image_mismatches:
            f.evidence.append(f"Image differs from the record, {m}.")
    return f


def investigate(customer_id: str, message: str, cls: Classification, proof: Optional[ProofDetails] = None,
                llm=None) -> Investigation:
    hints = cls.model_dump(exclude={"summary"})
    if proof:
        hints["from_image"] = proof.model_dump(include={"merchant", "amount", "date", "txn_id"})
    calls, summary, error, llm_txn = [], "", None, None
    if cls.category != "other":
        try:
            calls, summary, error = run_agent_loop(customer_id, message, hints, llm=llm)
            try:
                llm_txn = parse_model_json(summary).get("txn_id")
            except Exception:
                pass
        except Exception as e:  # e.g. missing API key: the checking part still runs on its own
            error = f"Investigator LLM failed, used rule-based lookups only: {e}"
    facts = build_facts(customer_id, message, cls, proof, calls, llm_txn=llm_txn)
    return Investigation(facts=facts, tool_calls=calls, llm_summary=summary, error=error)
