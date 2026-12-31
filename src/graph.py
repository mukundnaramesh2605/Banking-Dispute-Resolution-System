"""DisputeDesk multi-agent graph (LangGraph).

guard -> supervisor -> [vision] -> investigator -> [policy] -> risk -> [human_review] -> reply
The supervisor decides the next agent after every step (conditional edges):
- skips Vision when there is no image
- skips the policy search and goes straight to Risk (need_info) when the transaction
  cannot be identified, so the customer is asked for the missing details
- sends escalated cases to a human (graph pauses with interrupt) before the final reply
- stops after MAX_GRAPH_STEPS, so agents can never loop forever

Short-term memory: the graph state (saved per case by a SQLite checkpointer).
Long-term memory: the bank's past disputes (tools) + DisputeDesk's own audit log.
"""
from __future__ import annotations

import operator
import sqlite3
import uuid
from datetime import datetime
from functools import lru_cache
from types import SimpleNamespace
from typing import Annotated, Any, Optional, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from src import audit, config
from src.investigator import Facts, investigate
from src.policy_agent import policy_for_case
from src.reply import write_reply
from src.risk import RiskResult, assess, finalize
from src.supervisor import Classification, classify_complaint
from src.vision import ProofDetails, extract_proof
from src.guard import check_input

# Swappable in tests (fake LLM steps); the app uses the real functions.
DEPS = SimpleNamespace(check_input=check_input, classify=classify_complaint, extract_proof=extract_proof,
                       investigate=investigate, policy=policy_for_case, assess=assess, write_reply=write_reply)


class CaseState(TypedDict, total=False):
    case_id: str
    customer_id: str
    message: str
    image_path: Optional[str]
    image_name: Optional[str]
    guard: dict
    classification: dict
    vision: dict                 # {"ok", "details", "error"}
    investigation: dict          # {"facts", "tool_calls", "llm_summary", "error"}
    policy: dict
    risk: dict
    human_review: dict
    final_decision: str
    reply: dict
    memory: list                 # earlier DisputeDesk cases from this customer
    steps: int
    next: str
    route_log: Annotated[list, operator.add]   # agent order, appended by each node
    errors: Annotated[list, operator.add]


def _step(state: CaseState, name: str) -> dict:
    return {"steps": state.get("steps", 0) + 1, "route_log": [name]}


def _safe(name: str, fn, state: CaseState, fallback: dict) -> dict:
    """Run one agent; on any error keep going with a safe fallback and record the error."""
    try:
        return fn()
    except Exception as e:
        return {**fallback, "errors": [f"{name}: {type(e).__name__}: {e}"]}


# ---------------- nodes ----------------
def guard_node(state: CaseState) -> dict:
    out = _safe("guard", lambda: {"guard": DEPS.check_input(state.get("message", ""))}, state,
                {"guard": {"flagged": True, "score": None, "rule_hits": [], "source": "error",
                           "reason": "The guard could not run, so a person must check this message."}})
    return {**out, **_step(state, "guard")}


def supervisor_node(state: CaseState) -> dict:
    update = _step(state, "supervisor")
    if "classification" not in state:
        msg = (state.get("message") or "").strip()
        if not msg:
            update["classification"] = Classification(category="other", summary="Empty complaint").model_dump()
        else:
            update.update(_safe("supervisor", lambda: {"classification": DEPS.classify(msg).model_dump()}, state,
                                {"classification": Classification(category="other", summary="Classifier failed").model_dump()}))
            summ = (update.get("classification") or {}).get("summary") or ""
            if summ.startswith("(rule-based"):  # the LLM was unavailable: say so, so evals and the trace show it
                update["errors"] = update.get("errors", []) + [f"Classifier LLM failed, used rule-based classification {summ}"]
        update["memory"] = audit.customer_cases(state["customer_id"], exclude=state["case_id"])
    merged = {**state, **update}
    update["next"] = route(merged)
    return update


def route(s: dict) -> str:
    """The supervisor's routing rules. Pure function, unit tested."""
    if "risk" in s:  # a decision exists: only human review and the reply are left
        if s["risk"]["decision"] == "escalate" and "human_review" not in s:
            return "human_review"
        return "reply" if "reply" not in s else END
    if s.get("steps", 0) >= config.MAX_GRAPH_STEPS:
        return "risk"            # step limit: decide now with what we have
    if not (s.get("message") or "").strip():
        return "risk"            # empty complaint: ask the customer to describe the problem
    if (s.get("guard") or {}).get("flagged"):
        return "risk"            # possible manipulation: straight to a human via Risk
    cat = (s.get("classification") or {}).get("category")
    if s.get("image_path") and "vision" not in s and cat != "other":
        return "vision"
    if "investigation" not in s and cat != "other":
        return "investigator"
    facts = (s.get("investigation") or {}).get("facts") or {}
    if "policy" not in s and (cat == "other" or facts.get("txn_identified")):
        return "policy"          # no transaction found -> skip policy, Risk asks for details
    return "risk"


def vision_node(state: CaseState) -> dict:
    def run():
        res = DEPS.extract_proof(state["image_path"])
        d = res["details"]
        out = {"vision": {"ok": res["ok"], "details": d.model_dump() if d else None, "error": res["error"]}}
        if not res["ok"] and str(res["error"]).startswith("Could not read the image"):
            out["errors"] = [f"Vision LLM failed: {res['error'][:200]}"]
        return out
    return {**_safe("vision", run, state, {"vision": {"ok": False, "details": None, "error": "Vision failed"}}),
            **_step(state, "vision")}


def investigator_node(state: CaseState) -> dict:
    cls = Classification(**state["classification"])
    v = state.get("vision") or {}
    proof = ProofDetails(**v["details"]) if v.get("details") else None

    def run():
        inv = DEPS.investigate(state["customer_id"], state["message"], cls, proof)
        out = {"investigation": inv.model_dump()}
        if inv.error:
            out["errors"] = [inv.error]
        if v and not v.get("ok"):
            out["investigation"]["facts"]["evidence"].append(f"Image could not be used: {v.get('error')}")
        for past in state.get("memory", []):  # long-term memory: same transaction disputed before here?
            txn = (inv.facts.txn or {}).get("txn_id")
            if txn and past.get("txn_id") == txn:
                out["investigation"]["facts"]["evidence"].append(
                    f"This transaction was already disputed in case {past['case_id']} ({past['final_decision']}).")
        return out
    fallback = {"investigation": {"facts": Facts().model_dump(), "tool_calls": [], "llm_summary": "", "error": "failed"}}
    return {**_safe("investigator", run, state, fallback), **_step(state, "investigator")}


def policy_node(state: CaseState) -> dict:
    cls = state["classification"]
    def run():
        res = DEPS.policy(cls["category"], state["message"], cls.get("summary", ""))
        out = {"policy": res.model_dump()}
        if res.error:
            out["errors"] = [f"Policy LLM failed: {res.error[:200]}"]
        return out
    fallback = {"policy": {"covered": False, "answer": "", "sources": [], "rules": [], "chunks": [], "attempts": []}}
    return {**_safe("policy", run, state, fallback), **_step(state, "policy")}


def risk_node(state: CaseState) -> dict:
    cls = state.get("classification") or {"category": "other"}
    facts = Facts(**((state.get("investigation") or {}).get("facts") or {}))
    policy = state.get("policy") or {}
    text = "\n\n".join(f"[{c['file']}]\n{c['text']}" for c in policy.get("chunks", []))
    guard_flag = bool((state.get("guard") or {}).get("flagged"))

    def run():
        if not (state.get("message") or "").strip():
            r = finalize("other", facts, [], "need_info", 1.0, "The complaint was empty.", [])
            r.decision, r.missing_info = "need_info", ["a short description of the problem and the payment"]
            r.reason = "The complaint was empty, so we asked the customer to describe the problem."
            return {"risk": r.model_dump()}
        r = DEPS.assess(cls["category"], state["message"], facts, text, guard_flagged=guard_flag)
        out = {"risk": r.model_dump()}
        if r.error:
            out["errors"] = [r.error]
        if state.get("steps", 0) >= config.MAX_GRAPH_STEPS:
            out["errors"] = out.get("errors", []) + ["Step limit reached, decided with the evidence available."]
        return out
    fallback = {"risk": RiskResult(decision="escalate", confidence=0.0, reason="Risk step failed, sent to a human.",
                                   policy_files=[]).model_dump()}
    return {**_safe("risk", run, state, fallback), **_step(state, "risk")}


def human_review_node(state: CaseState) -> dict:
    """Pause the graph. The Streamlit Review Queue resumes it with the reviewer's choice."""
    audit.save_case({**state, "route_log": state.get("route_log", []) + ["human_review"]}, status="waiting_human")
    choice = interrupt({"case_id": state["case_id"], "risk": state["risk"],
                        "question": "Approve, reject or ask the customer for more information?"})
    action = choice.get("action") if isinstance(choice, dict) else str(choice)
    if action not in ("approve", "reject", "need_info"):
        action = "need_info"
    review = {"action": action, "reviewer": (choice or {}).get("reviewer", "reviewer"),
              "note": (choice or {}).get("note", ""), "at": datetime.now().isoformat(timespec="seconds")}
    return {"human_review": review, "final_decision": action, **_step(state, "human_review")}


def reply_node(state: CaseState) -> dict:
    risk = RiskResult(**state["risk"])
    cat = (state.get("classification") or {}).get("category", "other")
    decision = state.get("final_decision") or risk.decision
    if decision == "need_info" and state.get("human_review") and not risk.missing_info:
        risk.missing_info = [state["human_review"].get("note") or "any more details or proof that support your complaint"]
    out = _safe("reply", lambda: {"reply": DEPS.write_reply(risk, cat, decision=decision)}, state,
                {"reply": {"text": "Thank you, we have received your complaint and will be in touch.",
                           "source": "template", "note": "reply failed"}})
    note = (out.get("reply") or {}).get("note") or ""
    if note.startswith("Reply LLM failed"):  # a template was sent instead: show it in the trace
        out["errors"] = out.get("errors", []) + [note[:250]]
    out["final_decision"] = decision
    return {**out, **_step(state, "reply")}


# ---------------- graph ----------------
def build_graph(checkpointer=None):
    g = StateGraph(CaseState)
    for name, fn in (("guard", guard_node), ("supervisor", supervisor_node), ("vision", vision_node),
                     ("investigator", investigator_node), ("policy", policy_node), ("risk", risk_node),
                     ("human_review", human_review_node), ("reply", reply_node)):
        g.add_node(name, fn)
    g.add_edge(START, "guard")
    g.add_edge("guard", "supervisor")
    g.add_conditional_edges("supervisor", lambda s: s["next"],
                            {n: n for n in ("vision", "investigator", "policy", "risk", "human_review", "reply")} | {END: END})
    for n in ("vision", "investigator", "policy", "risk", "human_review"):
        g.add_edge(n, "supervisor")      # every agent reports back to the supervisor
    g.add_edge("reply", END)
    return g.compile(checkpointer=checkpointer)


@lru_cache(maxsize=1)
def get_app():
    """Compiled graph with a SQLite checkpointer (cases survive app restarts)."""
    from langgraph.checkpoint.sqlite import SqliteSaver

    conn = sqlite3.connect(str(config.CHECKPOINT_DB), check_same_thread=False)
    return build_graph(SqliteSaver(conn))


def _cfg(case_id: str) -> dict:
    return {"configurable": {"thread_id": case_id}, "recursion_limit": config.MAX_GRAPH_STEPS * 3}


def _finish(app, case_id: str) -> dict:
    snap = app.get_state(_cfg(case_id))
    state = dict(snap.values)
    waiting = "human_review" in (snap.next or ())
    status = "waiting_human" if waiting else "closed"
    audit.save_case(state, status=status)
    return {"case_id": case_id, "status": status, "state": state}


def start_case(customer_id: str, message: str, image_path: Optional[str] = None,
               image_name: Optional[str] = None, app=None) -> dict:
    """Run a new complaint through the agents. Returns {"case_id", "status", "state"}."""
    app = app or get_app()
    case_id = f"CASE-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4].upper()}"
    init: CaseState = {"case_id": case_id, "customer_id": customer_id.strip().upper(), "message": message or "",
                       "image_path": image_path, "image_name": image_name or (image_path and str(image_path).split("/")[-1]),
                       "steps": 0, "route_log": [], "errors": []}
    app.invoke(init, _cfg(case_id))
    return _finish(app, case_id)


def resume_case(case_id: str, action: str, reviewer: str = "reviewer", note: str = "", app=None) -> dict:
    """Continue a paused case with the human reviewer's choice: approve, reject or need_info."""
    app = app or get_app()
    if action not in ("approve", "reject", "need_info"):
        raise ValueError(f"Action must be approve, reject or need_info, not '{action}'.")
    snap = app.get_state(_cfg(case_id))
    if not snap.values or "human_review" not in (snap.next or ()):
        waiting = ", ".join(audit.pending_reviews().case_id) or "none"
        raise ValueError(f"No case waiting for review with ID '{case_id}'. Waiting cases: {waiting}")
    app.invoke(Command(resume={"action": action, "reviewer": reviewer, "note": note}), _cfg(case_id))
    return _finish(app, case_id)


def mermaid() -> str:
    """Diagram of the graph for the README / Home page."""
    return build_graph().get_graph().draw_mermaid()


if __name__ == "__main__":
    # python -m src.graph C016 "didnt book any ola ride, see screenshot" img_004.png
    # python -m src.graph --review CASE-... approve|reject|need_info "note"
    import sys

    a = sys.argv[1:]
    if a[:1] == ["--review"]:
        try:
            res = resume_case(a[1], a[2], reviewer="cli", note=a[3] if len(a) > 3 else "")
        except (ValueError, IndexError) as e:
            sys.exit(str(e) or "usage: python -m src.graph --review CASE_ID approve|reject|need_info [note]")
    elif len(a) >= 2:
        img = a[2] if len(a) > 2 else None
        res = start_case(a[0], a[1], image_path=str(config.IMAGE_DIR / img) if img and "/" not in img else img)
    else:
        sys.exit("usage: python -m src.graph CUSTOMER_ID \"message\" [image]  |  --review CASE_ID action [note]")
    s = res["state"]
    print(f"\ncase {res['case_id']}  status={res['status']}")
    print("agents:", " > ".join(n for n in s.get("route_log", []) if n != "supervisor"))
    r = s.get("risk") or {}
    print(f"decision: agent={r.get('decision')} final={s.get('final_decision', '(waiting for human)')} "
          f"conf={r.get('confidence')} files={r.get('policy_files')}")
    print("reason:", r.get("reason"))
    if s.get("errors"):
        print("errors:", s["errors"])
    if res["status"] == "waiting_human":
        print(f"\nWaiting for a human. Resume with:\n  python -m src.graph --review {res['case_id']} approve|reject|need_info \"note\"")
    else:
        print("\nreply:\n" + (s.get("reply") or {}).get("text", ""))
