"""Supervisor, part 1: read the complaint and find the category plus any details
(transaction ID, merchant, amount, date). Routing between agents lives in the graph."""
from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, field_validator

from src import config
from src.vision import ProofDetails, canonical_merchant, parse_model_json

Category = Literal["fraud", "duplicate", "wrong_amount", "not_received", "other"]
CATEGORY_POLICY = {
    "duplicate": "duplicate_charges.pdf",
    "fraud": "fraud_disputes.pdf",
    "wrong_amount": "wrong_amount.pdf",
    "not_received": "goods_not_received.pdf",
}
TXN_RE = re.compile(r"\bT\s?(\d{4})\b", re.I)


class Classification(BaseModel):
    category: Category = "other"
    txn_id: Optional[str] = None
    merchant: Optional[str] = None
    amount: Optional[float] = None
    date: Optional[str] = None
    summary: str = ""

    @field_validator("merchant", "amount", "date", "txn_id", mode="before")
    @classmethod
    def _clean(cls, v, info):
        """Reuse the Vision Agent's cleaning rules (amounts, dates, txn IDs, 'not found')."""
        return getattr(ProofDetails(**{info.field_name: v}), info.field_name)


PROMPT = """You sort card dispute complaints for a bank. Today is {today}.
Complaint: \"\"\"{message}\"\"\"

Categories:
- duplicate: charged two times for the same thing
- fraud: a payment the customer did not make or does not recognise
- wrong_amount: charged more than the correct price
- not_received: paid but goods, tickets or service never arrived
- other: anything else (ATM cash, UPI transfer, interest, fees, account requests...)

Return ONLY JSON: {{"category": "...", "txn_id": "T1234 or null", "merchant": "name or null",
"amount": number or null, "date": "YYYY-MM-DD or null (if no year is given, use the most recent such date that is not after today)",
"summary": "one short sentence"}}
Only fill a detail if the complaint states it. Never guess."""


# ---------- rule-based backup (used when the LLM is unavailable, e.g. daily rate limit) ----------
KEYWORDS = [  # checked in this order; first match wins ("called the store twice" is not a duplicate)
    ("other", r"\batm\b|\bupi\b|interest rate|\binterest\b|cheque|\bcheck bounce|close (my )?(savings )?account|loan|\bemi\b"),
    ("not_received", r"not (been )?delivered|never (been )?delivered|never (arrived|came|come|received|got|reached)|"
                     r"not (arrived|received|reached|come)|did ?n[o']?t (receive|get|arrive|reach|come)|"
                     r"have ?n[o']?t (received|got)|no delivery|tickets? never"),
    ("duplicate", r"\btwice\b|two times|2 times|double|duplicate|charged again"),
    ("wrong_amount", r"more than|overcharg|\bthe extra\b|extra (amount|charge|money)|wrong amount|instead of|"
                     r"\bbut (the )?(bill|receipt|invoice|price|fare)|(bill|receipt|invoice|price|fare) (shows|says|was|is)|too much"),
    ("fraud", r"not mine|not me|did ?n[o']?t (make|book|buy|order|do|use|authori[sz]e)|never (made|booked|bought|ordered|used)|"
              r"do ?n[o']?t (recogni[sz]e|know (this|it|about))|unauthori[sz]ed|fraud|stolen|someone (used|else)|not done by me"),
]
MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def classify_by_rules(message: str) -> Classification:
    """Keyword and pattern classifier. Less clever than the LLM, but works with no API at all."""
    low = message.lower()
    cat = next((c for c, pat in KEYWORDS if re.search(pat, low)), "other")
    from src.tools import _rows
    names = sorted((r["merchant"] for r in _rows("SELECT merchant FROM merchants")), key=len, reverse=True)
    merchant = next((n for n in names if re.search(rf"\b{re.escape(n.lower())}\b", low)), None)
    amt = re.search(r"(?:rs\.?|inr|₹)\s*([\d,]+(?:\.\d+)?)|([\d,]{3,}(?:\.\d+)?)\s*(?:rs|rupees|inr)\b", low)
    amount = float((amt.group(1) or amt.group(2)).replace(",", "")) if amt else None
    d = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*", low) or \
        re.search(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+(\d{1,2})\b", low)
    date = None
    if d:
        day, mon = (d.group(1), d.group(2)) if d.group(1).isdigit() else (d.group(2), d.group(1))
        date = config.resolve_date(int(day), MONTHS[mon[:3]])
    m = TXN_RE.search(message)
    return Classification(category=cat, merchant=merchant, amount=amount, date=date,
                          txn_id=f"T{m.group(1)}" if m else None, summary="(rule-based classification)")


def classify_complaint(message: str, llm=None) -> Classification:
    message = (message or "").strip()
    if not message:
        return Classification(category="other", summary="Empty complaint")
    try:
        if llm is None:
            from src.llm import get_llm
            llm = get_llm(config.CLASSIFIER_MODEL).bind(response_format={"type": "json_object"})
        data = parse_model_json(llm.invoke(PROMPT.format(today=config.today(), message=message[:2000])).content)
    except Exception as e:  # rate limit, API down, bad JSON: fall back to rules, and say so
        c = classify_by_rules(message)
        c.summary = f"(rule-based: LLM unavailable: {str(e)[:60]})"
        return c
    if data.get("category") not in CATEGORY_POLICY and data.get("category") != "other":
        data["category"] = "other"
    c = Classification(**data)
    m = TXN_RE.search(message)  # a txn ID typed by the customer beats the LLM's reading
    if m:
        c.txn_id = f"T{m.group(1)}"
    c.merchant = canonical_merchant(c.merchant)
    if c.date and c.date > config.today():  # a payment cannot be in the future: the LLM picked the wrong year
        c.date = config.resolve_date(int(c.date[8:10]), int(c.date[5:7]))
    return c
