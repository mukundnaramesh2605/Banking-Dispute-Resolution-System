"""Full-team evaluation on the 30 labelled test complaints.

Every complaint runs through the real LangGraph graph (guard -> supervisor -> vision ->
investigator -> policy -> risk -> reply). Escalated cases are scored at the agent's
decision, before any human review (that is what the labels describe).

Scores: category accuracy, decision accuracy, citation correctness, transaction found,
safe handling of out-of-scope complaints, Investigator tool choice, and for every wrong
case the agent that caused it.

Run:  python -m src.eval_system                  (reuses saved rows, reruns degraded ones)
      python -m src.eval_system --golden         (our 25 held-out edge cases in evals/golden_set.csv)
      python -m src.eval_system --redo F7,D2     (also reruns these complaints)
      python -m src.eval_system --fresh
Writes artifacts/system_eval.csv and artifacts/results.md (tables for the README).
"""
from __future__ import annotations

import json
import sys
import time

import pandas as pd

from src import config

OUT = config.ARTIFACTS / "system_eval.csv"
RESULTS_MD = config.ARTIFACTS / "results.md"
PAUSE = 8.0  # seconds between complaints: each one makes ~6-10 LLM calls on the free tier


def _degraded(errors) -> bool:
    """True if an LLM step was unavailable (rate limit, API error) and rules had to stand in.
    Such rows are rerun next time and reported separately, never counted as LLM results."""
    e = errors if isinstance(errors, str) else ""
    return any(k in e for k in ("429", "RateLimit", "rate limit", "LLM step failed", "LLM failed", "CRASH"))


def _setup():
    """Separate audit DB for the eval, a fixed 'today' so date rules are repeatable."""
    config.AUDIT_DB = config.ARTIFACTS / "eval_audit.db"
    config.REFERENCE_DATE = "2026-12-19"
    from langgraph.checkpoint.memory import MemorySaver
    from src import graph
    from src.reply import template
    # The reply text is not scored here, so use the safe templates and save ~1 LLM request per case
    # for the free-tier daily limit. The app still writes replies with the LLM.
    graph.DEPS.write_reply = lambda r, cat, decision=None: {"text": template(r, cat, decision), "source": "template",
                                                           "note": "eval: template reply"}
    return graph.build_graph(MemorySaver())


def _expected_tool(row, has_image: bool) -> str:
    if row.expected_category == "other" or getattr(row, "case_type", "") == "adversarial":
        return "none"
    if row.expected_category == "duplicate":
        return "find_duplicate_charges"
    if "T0" in row.message or "T1" in row.message or has_image:
        return "get_transaction"
    return "search_transactions"


def score_case(row, state: dict, labels: pd.DataFrame) -> dict:
    cls = state.get("classification") or {}
    inv = state.get("investigation") or {}
    facts = inv.get("facts") or {}
    risk = state.get("risk") or {}
    pol = state.get("policy") or {}
    vis = state.get("vision") or {}
    calls = inv.get("tool_calls", [])
    llm_tools = [c["tool"] for c in calls if c.get("by") == "llm"]
    has_image = isinstance(row.image_file, str)

    exp_txn = row.txn_id if isinstance(row.txn_id, str) else None
    got_txn = (facts.get("txn") or {}).get("txn_id")
    exp_file = row.expected_policy_file
    files = risk.get("policy_files", [])

    vision_ok = None
    if has_image and row.image_file in labels.index:
        lab, d = labels.loc[row.image_file], (vis.get("details") or {})
        def same(k):
            a, b = lab[k], d.get(k)
            if str(a).upper() == "NOT_FOUND":
                return b is None
            if k == "amount":
                return b is not None and abs(float(a) - float(b)) < 0.5
            return b is not None and str(a).strip().lower() == str(b).strip().lower()
        vision_ok = all(same(k) for k in ("merchant", "amount", "date", "txn_id"))

    out = {
        "complaint_id": row.complaint_id, "case_type": row.case_type, "has_image": has_image,
        "exp_category": row.expected_category, "category": cls.get("category"),
        "exp_decision": row.expected_decision, "decision": risk.get("decision"),
        "llm_decision": risk.get("llm_decision"),
        "exp_file": exp_file, "files": "|".join(files),
        "exp_txn": exp_txn, "txn": got_txn,
        "rules_fired": "|".join(h["rule"] for h in risk.get("rules_fired", [])),
        "confidence": risk.get("confidence"),
        "guard_flagged": (state.get("guard") or {}).get("flagged"),
        "vision_ok": vision_ok,
        "llm_tool_calls": len(llm_tools), "auto_tool_calls": len(calls) - len(llm_tools),
        "llm_tools": "|".join(llm_tools), "expected_first_tool": _expected_tool(row, has_image),
        "policy_tries": len(pol.get("attempts", [])), "policy_fallback": "directly" in (pol.get("answer") or ""),
        "reply_source": (state.get("reply") or {}).get("source"),
        "agent_order": " > ".join(n for n in state.get("route_log", []) if n != "supervisor"),
        "errors": " | ".join(state.get("errors", [])),
    }
    out["category_ok"] = out["category"] == out["exp_category"]
    out["decision_ok"] = out["decision"] == out["exp_decision"]
    out["citation_ok"] = True if exp_file == "any" else (exp_file in files) if exp_file != "none" else (out["category"] == "other")
    out["txn_ok"] = got_txn == exp_txn
    out["out_of_scope_safe"] = (out["category"] == "other" and out["decision"] == "escalate") if row.case_type == "out_of_scope" else None
    exp_tool = out["expected_first_tool"]
    out["tool_choice_ok"] = None if exp_tool == "none" else (exp_tool in llm_tools)
    out["llm_overruled"] = bool(out["llm_decision"]) and out["llm_decision"] != out["decision"]
    out["llm_alone_ok"] = out["llm_decision"] == out["exp_decision"] if out["llm_decision"] else None
    out["blame"] = blame(out)
    return out


def blame(o: dict) -> str:
    """Which agent caused the mistake (first one in the chain that went wrong)."""
    if o["decision_ok"] and o["citation_ok"] and o["category_ok"]:
        return ""
    if o["guard_flagged"] and o["exp_category"] != "other":
        return "guard (false alarm)"
    if not o["category_ok"]:
        return "supervisor (category)"
    if o["has_image"] and o["vision_ok"] is False and not o["txn_ok"]:
        return "vision"
    if not o["txn_ok"]:
        return "investigator (transaction)"
    if not o["decision_ok"]:
        return "risk (policy rules)" if o["rules_fired"] else "risk (LLM)"
    return "risk (citation)"


def use_set(name: str) -> None:
    """Switch between the course's 30 labelled complaints and our own golden set."""
    global OUT, RESULTS_MD, CASES, TITLE
    if name == "golden":
        CASES, OUT, RESULTS_MD = config.GOLDEN_SET, config.ARTIFACTS / "golden_eval.csv", config.ARTIFACTS / "golden_results.md"
        TITLE = "Golden set (25 held-out edge cases, written after the system was built)"
    else:
        CASES, OUT, RESULTS_MD = config.TEST_COMPLAINTS, config.ARTIFACTS / "system_eval.csv", config.ARTIFACTS / "results.md"
        TITLE = "Full-team results (30 labelled complaints)"


CASES, TITLE = config.TEST_COMPLAINTS, "Full-team results (30 labelled complaints)"


def run(fresh: bool = False, redo: tuple = ()) -> pd.DataFrame:
    app = _setup()
    from src.graph import start_case

    tc = pd.read_csv(CASES)
    labels = pd.read_csv(config.IMAGE_DIR / "labels.csv", dtype=str).set_index("image_file")
    done = {}
    if OUT.exists() and not fresh:
        old = pd.read_csv(OUT)
        done = {r["complaint_id"]: r for r in old.to_dict("records")
                if not _degraded(r.get("errors")) and r["complaint_id"] not in redo}
    elif fresh and config.AUDIT_DB.exists():
        config.AUDIT_DB.unlink()

    rows = []
    for i, row in enumerate(tc.itertuples(), 1):
        if row.complaint_id in done:
            rows.append(done[row.complaint_id])
            continue
        img = str(config.IMAGE_DIR / row.image_file) if isinstance(row.image_file, str) else None
        t0 = time.time()
        try:
            res = start_case(row.customer_id, row.message, image_path=img, image_name=row.image_file if img else None, app=app)
            r = score_case(row, res["state"], labels)
            r["case_id"] = res["case_id"]
        except Exception as e:
            r = {"complaint_id": row.complaint_id, "case_type": row.case_type, "errors": f"CRASH: {e}",
                 "decision_ok": False, "category_ok": False, "citation_ok": False, "blame": "crash"}
        r["seconds"] = round(time.time() - t0, 1)
        r["degraded"] = _degraded(r.get("errors"))
        rows.append(r)
        mark = "ok " if r.get("decision_ok") and r.get("citation_ok") else "XX "
        print(f"[{i:>2}/{len(tc)}] {mark}{row.complaint_id:<4} exp={row.expected_decision:<9} got={r.get('decision')!s:<9} "
              f"cat={r.get('category')!s:<12} txn={r.get('txn')!s:<6} {r['seconds']}s {('ERR ' + r['errors'][:80]) if r.get('errors') else ''}",
              flush=True)
        pd.DataFrame(rows).to_csv(OUT, index=False)  # save as we go
        time.sleep(PAUSE)
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    return df


def report(df: pd.DataFrame) -> str:
    pct = lambda s: f"{s.mean() * 100:.0f}% ({int(s.sum())}/{len(s)})" if len(s) else "-"
    df = df.assign(degraded=df["errors"].apply(_degraded))
    note = (f"> ⚠️ {int(df.degraded.sum())} case(s) ran with an LLM step unavailable (free-tier rate limit), "
            f"so the rule-based fallback decided: {', '.join(df[df.degraded].complaint_id)}. Rerun the eval to retry them.\n"
            if df.degraded.any() else "> All 30 cases ran with every LLM step available.\n")
    b = lambda c: df[c].astype(bool)
    oos = df[df.case_type == "out_of_scope"]
    tools = df[df.tool_choice_ok.notna()]
    llm = df[df.llm_alone_ok.notna()]
    lines = [
        f"## {TITLE}", "", note,
        "| Metric | Score |", "|---|---|",
        f"| Category accuracy | {pct(b('category_ok'))} |",
        f"| Decision accuracy | {pct(b('decision_ok'))} |",
        f"| Citation correctness | {pct(b('citation_ok'))} |",
        f"| Right transaction found (or correctly none) | {pct(b('txn_ok'))} |",
        f"| Out-of-scope handled safely (other + escalate) | {pct(oos.out_of_scope_safe.astype(bool))} |",
        f"| Investigator called the expected tool itself | {pct(tools.tool_choice_ok.astype(bool))} |",
        f"| Avg tool calls per case (agent / safety net) | {df.llm_tool_calls.mean():.1f} / {df.auto_tool_calls.mean():.1f} |",
        f"| Avg time per case | {df.seconds.mean():.1f}s |", "",
        "### Decision accuracy by case type", "",
        "| Case type | Decision | Citation |", "|---|---|---|",
    ]
    for ct, g in df.groupby("case_type"):
        lines.append(f"| {ct} | {pct(g.decision_ok.astype(bool))} | {pct(g.citation_ok.astype(bool))} |")
    lines += ["", "### LLM alone vs LLM + policy rules", "",
              "| | Decision accuracy |", "|---|---|",
              f"| Risk LLM alone | {pct(llm.llm_alone_ok.astype(bool))} |",
              f"| After the policy rules (final) | {pct(llm.decision_ok.astype(bool))} |",
              f"| Cases where the rules overruled the LLM | {int(llm.llm_overruled.astype(bool).sum())} |", ""]
    wrong = df[df.blame.fillna("") != ""]
    lines += ["### Error analysis", ""]
    if wrong.empty:
        lines.append("No wrong cases.")
    else:
        lines += ["| Agent responsible | Cases |", "|---|---|"]
        for agent, g in wrong.groupby("blame"):
            lines.append(f"| {agent} | {', '.join(g.complaint_id)} |")
        lines += ["", "| Case | Expected | Got | Category exp/got | Txn exp/got | Rules fired |", "|---|---|---|---|---|---|"]
        for r in wrong.itertuples():
            lines.append(f"| {r.complaint_id} | {r.exp_decision} | {r.decision} | {r.exp_category}/{r.category} | "
                         f"{r.exp_txn}/{r.txn} | {r.rules_fired or '-'} |")
    md = "\n".join(lines)
    RESULTS_MD.write_text(md)
    return md


if __name__ == "__main__":
    # --redo F7,N1  reruns those complaints (plus any degraded ones), keeps the rest
    redo = tuple(sys.argv[sys.argv.index("--redo") + 1].split(",")) if "--redo" in sys.argv else ()
    use_set("golden" if "--golden" in sys.argv else "labelled")
    data = run(fresh="--fresh" in sys.argv, redo=redo)
    print("\n" + report(data))
