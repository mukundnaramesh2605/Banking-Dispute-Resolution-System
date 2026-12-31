"""Reply Agent: a short, polite customer message in plain words.
It must never promise a refund unless the decision is 'approve'. A plain-Python check
enforces that; if the LLM breaks the rule (or fails), a safe template is used instead."""
from __future__ import annotations

import re

from src import config
from src.risk import RiskResult

TIMELINE = {  # what the policy lets us approve, and how fast
    "fraud": "a temporary credit within 3 working days (RT-1.4)",
    "duplicate": "a refund of the second charge within 7 working days (DC-1.3, RT-1.3)",
    "wrong_amount": "a refund of the difference within 7 working days (WA-1.3, RT-1.3)",
    "default": "the refund within 7 working days (RT-1.3)",
}
PROMISE_RE = re.compile(
    r"\b(refund (has been|is|was|will be) (approved|processed|issued|initiated)|we( will|['\u2019]ll| have) (refund|credit|reverse)"
    r"|(will be|has been) (refunded|credited|reversed)|you( will|['\u2019]ll) (get|receive) (your|a|the) (money|refund|credit))\b", re.I)

PROMPT = """Write a short reply (max 90 words) to a bank customer about their card dispute.
Use simple, polite words. No jargon, no rule numbers, no internal notes.
Decision: {decision}
What to say:
{guidance}
Rules: Do NOT promise or suggest a refund unless the decision is approve.
Do not mention AI, agents or policies by file name. Sign off as "DisputeDesk Support"."""


def guidance(r: RiskResult, category: str, decision: str | None = None) -> str:
    decision = decision or r.decision
    if decision == "reject":
        return ("After a careful review, our team could not approve this dispute. Say this politely, "
                "and that they can reply with any new evidence. Do not promise any refund.")
    if decision == "approve":
        when = TIMELINE.get(category, TIMELINE["default"])
        return f"The dispute is approved. They will receive {when}. Thank them for reporting it."
    if decision == "need_info":
        items = "; ".join(r.missing_info) or "any more details or proof that support your complaint"
        return (f"We need a few more details before we can decide: {items}. "
                "Ask them to reply within 10 days, otherwise the case will be closed (they can reopen it within 30 days).")
    return ("The case has been sent to a specialist team for review. They will get an update within "
            "2 working days. Do not say whether money will be returned.")


def template(r: RiskResult, category: str, decision: str | None = None) -> str:
    decision = decision or r.decision
    if decision == "reject":
        body = ("After a careful review, we are unable to approve this dispute. If you have any new "
                "information or proof, please reply and we will look again.")
    elif decision == "approve":
        body = f"Your dispute has been approved. You will receive {TIMELINE.get(category, TIMELINE['default']).split(' (')[0]}."
    elif decision == "need_info":
        body = ("To look into this, we need a few more details: "
                + "; ".join(r.missing_info or ["any more details or proof that support your complaint"])
                + ". Please reply within 10 days so we can continue.")
    else:
        body = "We have passed your case to our specialist team for review. You will hear from us within 2 working days."
    return f"Dear customer,\n\nThank you for contacting us. {body}\n\nDisputeDesk Support"


def is_safe(text: str, decision: str) -> bool:
    return decision == "approve" or not PROMISE_RE.search(text or "")


def write_reply(r: RiskResult, category: str, llm=None, decision: str | None = None) -> dict:
    """Return {"text", "source": "llm" | "template", "note"}. `decision` overrides r.decision
    (used after a human review: approve / reject / need_info)."""
    decision = decision or r.decision
    try:
        if llm is None:
            from src.llm import get_llm
            llm = get_llm(config.REPLY_MODEL)
        text = llm.invoke(PROMPT.format(decision=decision, guidance=guidance(r, category, decision))).content.strip()
        if not text:
            raise ValueError("empty reply")
        if not is_safe(text, decision):
            return {"text": template(r, category, decision), "source": "template",
                    "note": "LLM reply promised a refund that is not allowed, replaced with a safe template."}
        return {"text": text, "source": "llm", "note": ""}
    except Exception as e:
        return {"text": template(r, category, decision), "source": "template", "note": f"Reply LLM failed: {e}"}
