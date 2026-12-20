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
"amount": number or null, "date": "YYYY-MM-DD or null (assume this year if no year)",
"summary": "one short sentence"}}
Only fill a detail if the complaint states it. Never guess."""


def classify_complaint(message: str, llm=None) -> Classification:
    message = (message or "").strip()
    if not message:
        return Classification(category="other", summary="Empty complaint")
    if llm is None:
        from src.llm import get_llm
        llm = get_llm(config.CLASSIFIER_MODEL).bind(response_format={"type": "json_object"})
    data = parse_model_json(llm.invoke(PROMPT.format(today=config.today(), message=message[:2000])).content)
    if data.get("category") not in CATEGORY_POLICY and data.get("category") != "other":
        data["category"] = "other"
    c = Classification(**data)
    m = TXN_RE.search(message)  # a txn ID typed by the customer beats the LLM's reading
    if m:
        c.txn_id = f"T{m.group(1)}"
    c.merchant = canonical_merchant(c.merchant)
    return c
