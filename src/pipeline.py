"""Run every agent on one complaint, in order, without LangGraph.
Handy for quick manual checks; the LangGraph graph calls the same functions.

python -m src.pipeline C001 "I was charged twice for my Amazon order on 20 November, Rs. 4,500 each"
python -m src.pipeline C016 "didnt book any ola ride, see screenshot" img_004.png
"""
import sys
import time

from src import config
from src.guard import check_input
from src.investigator import investigate
from src.policy_agent import policy_for_case
from src.reply import write_reply
from src.risk import assess
from src.supervisor import classify_complaint
from src.vision import extract_proof

def run(customer_id: str, message: str, image_path: str | None = None, verbose: bool = True) -> dict:
    log = lambda *a: print(*a, flush=True) if verbose else None
    t0 = time.time()

    guard = check_input(message)
    log(f"[guard] flagged={guard['flagged']} score={guard['score']}")

    cls = classify_complaint(message)
    log(f"[supervisor] {cls.model_dump()}")

    proof = None
    if image_path:
        v = extract_proof(config.IMAGE_DIR / image_path if "/" not in image_path else image_path)
        proof = v["details"] if v["ok"] else None
        log(f"[vision] {proof.display() if proof else v['error']}")

    inv = investigate(customer_id, message, cls, proof)
    log(f"[investigator] {len(inv.tool_calls)} tool calls, txn={inv.facts.txn and inv.facts.txn['txn_id']}, "
        f"{inv.facts.identify_note}")
    for e in inv.facts.evidence:
        log(f"   evidence: {e}")

    policy = policy_for_case(cls.category, message, cls.summary)
    log(f"[policy] covered={policy.covered} sources={policy.sources} tries={len(policy.attempts)}"
        f"{' (fallback: ' + policy.answer + ')' if 'directly' in policy.answer else ''}")

    policy_text = "\n\n".join(f"[{c['file']}]\n{c['text']}" for c in policy.chunks)
    risk = assess(cls.category, message, inv.facts, policy_text,
                  policy_covered=policy.covered, guard_flagged=guard["flagged"])
    log(f"[risk] LLM said {risk.llm_decision} -> FINAL {risk.decision.upper()} "
        f"(confidence {risk.confidence}) files={risk.policy_files}\n   reason: {risk.reason}")

    reply = write_reply(risk, cls.category)
    log(f"[reply] ({reply['source']})\n{reply['text']}\n[done in {time.time() - t0:.1f}s]")
    return {"guard": guard, "classification": cls, "proof": proof, "investigation": inv,
            "policy": policy, "risk": risk, "reply": reply}


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    run(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
