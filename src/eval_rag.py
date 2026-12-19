"""Evaluate policy search on the 20 policy questions.

Part 1 (no LLM, fast, free): retrieval for both chunk sizes.
    hit@1 = right file is the top result, hit@3 = right file is in the top 3.
Part 2 (LLM): the full Policy Agent on the small index.
    file correct, coverage correct (says "not covered" for the 5 out-of-scope questions).

Run: python -m src.eval_rag          (cached, reruns only failed rows)
     python -m src.eval_rag --fresh
"""
import sys
import time

import pandas as pd

from src import config
from src.llm import is_fatal_api_error
from src.policy_agent import answer_policy
from src.rag import CHUNK_SIZES, PolicyRetriever

OUT_RET = config.ARTIFACTS / "rag_retrieval_eval.csv"
OUT_AGENT = config.ARTIFACTS / "policy_agent_eval.csv"


def retrieval_eval(questions: pd.DataFrame) -> pd.DataFrame:
    covered = questions[questions.covered_by_policy == "yes"]
    rows = []
    for name, (size, _) in CHUNK_SIZES.items():
        r = PolicyRetriever(name)
        for q in covered.itertuples():
            hits = r.search(q.question, k=3)
            files = [h["file"] for h in hits]
            rows.append({"index": f"{name} ({size} chars)", "question": q.question, "expected": q.expected_file,
                         "top1": files[0], "hit@1": files[0] == q.expected_file,
                         "hit@3": q.expected_file in files, "top_score": hits[0]["score"]})
        # how close do out-of-scope questions get? (lower is better)
        for q in questions[questions.covered_by_policy == "no"].itertuples():
            rows.append({"index": f"{name} ({size} chars)", "question": q.question, "expected": "none",
                         "top1": r.search(q.question, k=1)[0]["file"], "hit@1": None, "hit@3": None,
                         "top_score": r.search(q.question, k=1)[0]["score"]})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_RET, index=False)
    return df


def agent_eval(questions: pd.DataFrame, fresh: bool, pause: float = 3.0) -> pd.DataFrame:
    cached = {}
    if OUT_AGENT.exists() and not fresh:
        old = pd.read_csv(OUT_AGENT)
        cached = {r["question"]: r for r in old.to_dict("records") if pd.isna(r.get("error"))}
    rows = []
    for i, q in enumerate(questions.itertuples(), 1):
        if q.question in cached:
            rows.append(cached[q.question])
            continue
        res = answer_policy(q.question)
        expected_cov = q.covered_by_policy == "yes"
        rows.append({
            "question": q.question, "expected_file": q.expected_file, "expected_covered": expected_cov,
            "covered": res.covered, "sources": "|".join(res.sources), "rules": "|".join(res.rules),
            "attempts": len(res.attempts), "answer": res.answer, "error": res.error,
            "coverage_correct": res.covered == expected_cov,
            "file_correct": (q.expected_file in res.sources) if expected_cov else (not res.covered),
        })
        print(f"[{i}/{len(questions)}] covered={res.covered} tries={len(res.attempts)} "
              f"sources={res.sources} {'ERROR ' + res.error if res.error else ''}", flush=True)
        if res.error and is_fatal_api_error(res.error):
            sys.exit(f"Stopping: {res.error}")
        time.sleep(pause)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_AGENT, index=False)
    return df


if __name__ == "__main__":
    qs = pd.read_csv(config.POLICY_QUESTIONS)

    ret = retrieval_eval(qs)
    cov = ret[ret.expected != "none"]
    print("\nRetrieval only (15 covered questions):")
    print((cov.groupby("index")[["hit@1", "hit@3"]].mean() * 100).round(1).to_string())
    print("\nAverage top similarity, covered vs out-of-scope:")
    print(ret.assign(kind=ret.expected.eq("none").map({True: "out_of_scope", False: "covered"}))
          .groupby(["index", "kind"])["top_score"].mean().round(3).unstack().to_string())

    if "--retrieval-only" not in sys.argv:
        ag = agent_eval(qs, fresh="--fresh" in sys.argv)
        print("\nPolicy Agent (small index + LLM check and retry):")
        print(f"  Right policy file (15 covered):  {ag[ag.expected_covered].file_correct.sum()}/15")
        print(f"  Said 'not covered' (5 out of scope): {(~ag[~ag.expected_covered].covered).sum()}/5")
        print(f"  Coverage decision correct:       {ag.coverage_correct.sum()}/20")
        print(f"  Questions that needed a retry:   {(ag.attempts > 1).sum()}")
        wrong = ag[~ag.file_correct.astype(bool)]
        if len(wrong):
            print("\nMistakes:\n", wrong[["question", "expected_file", "sources", "covered"]].to_string())
