"""Risk Agent.

Step 1 (LLM): read the evidence and the policy text, propose a decision, a confidence
score and a short reason.
Step 2 (policy engine, plain Python): check every hard rule from the policy files.
Any rule that fires beats the LLM. If none fires, the case is approved only when the policy's
own approval conditions are met, even if the LLM was more cautious. The LLM can never approve
a refund the rules do not allow, and every rule that fires names its policy file.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

from src import config
from src.investigator import Facts
from src.supervisor import CATEGORY_POLICY
from src.vision import parse_model_json

Decision = Literal["approve", "need_info", "escalate"]
HV, RI = "high_value_and_repeat_cases.pdf", "required_information.pdf"


class RuleHit(BaseModel):
    rule: str
    file: str
    decision: Decision
    note: str


class RiskResult(BaseModel):
    decision: Decision
    confidence: float
    reason: str
    policy_files: list[str]
    rules_fired: list[RuleHit] = Field(default_factory=list)
    llm_decision: Optional[Decision] = None
    llm_reason: str = ""
    missing_info: list[str] = Field(default_factory=list)
    priority: Literal["normal", "high"] = "normal"
    error: Optional[str] = None


# ---------- policy engine ----------
def check_rules(category: str, f: Facts, guard_flagged: bool = False) -> list[RuleHit]:
    """Return every hard rule that applies. Pure function, easy to unit test."""
    hits: list[RuleHit] = []
    add = lambda r, file, d, n: hits.append(RuleHit(rule=r, file=file, decision=d, note=n))

    if guard_flagged:
        add("GUARD", "-", "escalate", "The Input Guard flagged this message, so a person must check it.")
    if category == "other":
        add("SCOPE", "-", "escalate", "Not a card dispute covered by the policy, a human must handle it.")
        return hits
    if not f.customer_found:
        add("RI-1.1", RI, "need_info", "Customer could not be found.")
        return hits
    if f.image_txn_not_found:
        add("RI-1.8", RI, "need_info", "Transaction ID in the image is not in our records.")
    if not f.txn_identified:
        rule = "RI-1.3" if f.candidates else "RI-1.2"
        add(rule, RI, "need_info", f.identify_note or "Transaction could not be identified.")
        if f.is_repeat_disputer:
            add("HV-1.3", HV, "escalate", f"{f.rejected_12m} rejected disputes in 12 months.")
        return hits

    # escalate rules (HV-1 is checked first)
    if f.amount > config.AUTO_APPROVE_LIMIT:
        add("HV-1.1", HV, "escalate", f"Amount Rs. {f.amount:,.0f} is above Rs. {config.AUTO_APPROVE_LIMIT:,}.")
    if f.is_repeat_disputer:
        add("HV-1.3", HV, "escalate", f"{f.rejected_12m} rejected disputes in 12 months.")
    if f.days_since_txn is not None and f.days_since_txn > config.DISPUTE_WINDOW_DAYS:
        add("RT-1.1", "refund_timelines.pdf", "escalate", f"Raised {f.days_since_txn} days after the payment.")
    if category == "fraud" and f.is_foreign and not f.card_present:
        add("FP-1.2", "foreign_payments.pdf", "escalate", "Online foreign payment reported as not made by the customer.")
    if category == "fraud" and f.trust_level in ("unknown", "risky", "not_listed"):
        add("FD-1.4", "fraud_disputes.pdf", "escalate", f"Merchant is {f.trust_level}.")
    if category == "not_received" and f.amount > config.GOODS_NOT_RECEIVED_LIMIT:
        add("GN-1.5", "goods_not_received.pdf", "escalate",
            f"Amount Rs. {f.amount:,.0f} is above the Rs. {config.GOODS_NOT_RECEIVED_LIMIT:,} limit for this type.")

    # need-more-information rules
    if category == "fraud" and f.is_foreign and f.card_present:
        add("FP-1.3", "foreign_payments.pdf", "need_info", "Card-present foreign payment: ask if the customer was travelling.")
    if category == "fraud" and f.is_recurring:
        add("FD-1.3", "fraud_disputes.pdf", "need_info", "Recurring charge, likely a subscription.")
    if category == "duplicate" and not f.txn_in_duplicate_group:
        add("DC-1.4", "duplicate_charges.pdf", "need_info", "No duplicate charge found in our records.")
    if category == "wrong_amount":
        if f.proof_amount is None:
            add("WA-1.2", "wrong_amount.pdf", "need_info", "No readable proof of the correct amount.")
        elif f.proof_amount >= f.amount:
            add("WA-1.4", "wrong_amount.pdf", "need_info", "Proof does not show a lower amount than the charge.")
    if category == "not_received" and f.days_since_expected_delivery is not None and f.days_since_expected_delivery < 7:
        add("GN-1.1", "goods_not_received.pdf", "need_info",
            "The expected delivery date has not passed yet; the customer must wait 7 days after it."
            if f.days_since_expected_delivery < 0 else
            f"Only {f.days_since_expected_delivery} day(s) since the expected delivery date; the customer must wait 7.")
    if category == "not_received" and not f.merchant_contacted:
        add("GN-1.2", "goods_not_received.pdf", "need_info", "Customer has not said the merchant was contacted.")
    return hits


def approval_allowed(category: str, f: Facts) -> bool:
    """Positive conditions from the policy for an automatic approval."""
    if not f.txn_identified or f.amount is None or f.amount > config.AUTO_APPROVE_LIMIT:
        return False
    return {
        "duplicate": f.txn_in_duplicate_group,                                                   # DC-1.3
        "fraud": f.trust_level == "trusted" and not f.is_foreign and not f.is_recurring
                 and f.rejected_12m < config.REPEAT_REJECTED_LIMIT,                               # FD-1.1
        "wrong_amount": f.proof_amount is not None and f.proof_amount < f.amount,                 # WA-1.3
        "not_received": f.merchant_contacted and f.amount <= config.GOODS_NOT_RECEIVED_LIMIT     # GN-1.3
                        and (f.days_since_expected_delivery is None or f.days_since_expected_delivery >= 7),
    }.get(category, False)


MISSING = {
    "RI-1.1": "your customer ID",
    "RI-1.2": "the transaction ID, or the merchant, amount and date of the payment",
    "RI-1.3": "which payment you mean (several payments match)",
    "RI-1.8": "the correct transaction ID and a clear proof image (the ID shown is not in our records)",
    "DC-1.4": "a statement or screenshot that shows both charges",
    "FD-1.3": "confirmation that you do not recognise this subscription",
    "FP-1.3": "whether you were travelling abroad at the time of the payment",
    "WA-1.2": "a receipt, invoice or bill that shows the correct final amount",
    "WA-1.4": "what you believe is wrong, as the bill does not show a lower amount than the charge",
    "GN-1.2": "confirmation that you contacted the merchant first, and their reply",
    "GN-1.1": "confirmation that the order still has not arrived, once 7 days have passed since the expected delivery date",
}


def finalize(category: str, f: Facts, hits: list[RuleHit], llm_decision: Optional[str],
             llm_conf: float, llm_reason: str, llm_files: list[str]) -> RiskResult:
    escalate = [h for h in hits if h.decision == "escalate"]
    need = [h for h in hits if h.decision == "need_info"]
    cat_file = CATEGORY_POLICY.get(category)

    if escalate:
        decision, deciding = "escalate", escalate
    elif need:
        decision, deciding = "need_info", need
    elif approval_allowed(category, f):
        decision, deciding = "approve", []
    else:  # no hard rule fired, policy conditions for approval not met: trust the LLM, but never approve
        decision = llm_decision if llm_decision in ("need_info", "escalate") else "need_info"
        deciding = []

    files = [h.file for h in deciding if h.file != "-"]
    if not files and cat_file:
        files = [cat_file]
    files += [x for x in llm_files if (config.POLICY_DIR / str(x)).is_file()]  # never cite a file that does not exist
    files = list(dict.fromkeys(files))

    if deciding:
        reason = " ".join(f"{h.note} ({h.rule})" for h in deciding)
        confidence = 0.95
    elif decision == "approve":
        reason = llm_reason if llm_decision == "approve" and llm_reason else \
            f"All conditions for an automatic approval under {cat_file} are met."
        confidence = max(llm_conf, 0.85) if llm_decision == "approve" else 0.85
    else:
        # the LLM may have argued for an approval the policy does not allow: do not show that as the reason
        reason = llm_reason if llm_reason and llm_decision == decision else \
            "The evidence is not enough for an automatic decision."
        confidence = min(llm_conf, 0.7)
    if f.is_frequent_disputer:
        reason += f" Note: {f.disputes_12m} disputes in the last 12 months."

    missing = [MISSING[h.rule] for h in need if h.rule in MISSING] if decision == "need_info" else []
    if decision == "need_info" and category == "fraud":
        missing.append("whether your card is still with you and whether it has been blocked (FD-1.6)")
    if decision == "need_info" and not missing:
        missing.append("any more details or proof that support your complaint")

    return RiskResult(
        decision=decision, confidence=round(confidence, 2), reason=reason.strip(), policy_files=files,
        rules_fired=hits, llm_decision=llm_decision, llm_reason=llm_reason, missing_info=missing,
        priority="high" if (f.amount or 0) > config.HIGH_PRIORITY_LIMIT else "normal",
    )


# ---------- LLM step ----------
PROMPT = """You are the Risk Agent of a bank dispute team. Decide using ONLY the policy text.
Category: {category}
Complaint: \"\"\"{message}\"\"\"
Evidence from the bank's records:
{facts}
Policy text:
{policy}

Return ONLY JSON:
{{"decision": "approve" | "need_info" | "escalate",
  "confidence": number between 0 and 1,
  "reason": "1-2 plain sentences that quote rule numbers like DC-1.3",
  "policy_files": ["file names you relied on"]}}"""


def assess(category: str, message: str, facts: Facts, policy_text: str,
           guard_flagged: bool = False, llm=None) -> RiskResult:
    hits = check_rules(category, facts, guard_flagged)
    llm_dec, conf, reason, files, error = None, 0.5, "", [], None
    if category != "other":
        try:
            if llm is None:
                from src.llm import get_llm
                llm = get_llm(config.RISK_MODEL).bind(response_format={"type": "json_object"})
            fact_view = facts.model_dump(exclude={"txn", "candidates"})
            out = parse_model_json(llm.invoke(PROMPT.format(
                category=category, message=message[:1500],
                facts=json_lines(fact_view), policy=policy_text[:3500])).content)
            llm_dec = out.get("decision") if out.get("decision") in ("approve", "need_info", "escalate") else None
            conf = float(out.get("confidence", 0.5) or 0.5)
            reason, files = str(out.get("reason", "")), list(out.get("policy_files", []))
        except Exception as e:  # API down: the policy engine still decides safely
            error = f"Risk LLM failed, decision made by policy rules only: {e}"
    result = finalize(category, facts, hits, llm_dec, conf, reason, files)
    result.error = error
    return result


def json_lines(d: dict) -> str:
    return "\n".join(f"- {k}: {v}" for k, v in d.items() if v not in (None, [], "", False))
