"""Evaluate the Vision Agent on the 40 proof images against labels.csv.

Run:  python -m src.eval_vision            (uses cached results if present)
      python -m src.eval_vision --fresh    (calls the API for every image again)
Writes artifacts/vision_eval.csv and prints a summary table.
"""
import sys
import time

import pandas as pd

from src import config
from src.llm import is_fatal_api_error
from src.vision import extract_proof

FIELDS = ["merchant", "amount", "date", "txn_id"]
OUT = config.ARTIFACTS / "vision_eval.csv"


def _norm(field, v):
    if v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip().upper() == "NOT_FOUND":
        return "NOT_FOUND"
    if field == "amount":
        return f"{float(v):.2f}"
    return str(v).strip().lower()


def run(fresh: bool = False, pause: float = 2.0) -> pd.DataFrame:
    labels = pd.read_csv(config.IMAGE_DIR / "labels.csv", dtype=str)
    done = {} if fresh or not OUT.exists() else pd.read_csv(OUT, dtype=str).set_index("image_file").to_dict("index")

    rows = []
    for _, lab in labels.iterrows():
        img = lab["image_file"]
        if img in done and pd.isna(done[img].get("error")):  # reuse a successful cached read
            rows.append({"image_file": img, **{f"pred_{f}": done[img].get(f"pred_{f}") for f in FIELDS}, "error": None})
            continue
        res = extract_proof(config.IMAGE_DIR / img)
        d = res["details"]
        rows.append({
            "image_file": img,
            **{f"pred_{f}": (getattr(d, f) if d else None) for f in FIELDS},
            "error": res["error"],
        })
        print(f"{img}: {'ok' if res['ok'] else res['error']}")
        if not res["ok"] and is_fatal_api_error(res["error"]):
            sys.exit(f"\nStopping: {res['error']}\nFix the model name or key in .env and rerun.")
        time.sleep(pause)  # stay under the free-tier rate limit

    pred = pd.DataFrame(rows)
    df = labels.merge(pred, on="image_file")
    for f in FIELDS:
        df[f"ok_{f}"] = [_norm(f, a) == _norm(f, b) for a, b in zip(df[f], df[f"pred_{f}"])]
    df["all_correct"] = df[[f"ok_{f}" for f in FIELDS]].all(axis=1)
    df.to_csv(OUT, index=False)
    return df


def summary(df: pd.DataFrame) -> pd.DataFrame:
    df = df.assign(group=df["quality"].where(df["quality"] == "clear", "hard"))
    table = df.groupby("group")[[f"ok_{f}" for f in FIELDS] + ["all_correct"]].mean()
    table.loc["overall"] = df[[f"ok_{f}" for f in FIELDS] + ["all_correct"]].mean()
    table = (table * 100).round(1)
    table.columns = FIELDS + ["all 4 correct"]

    # Honesty: fields labelled NOT_FOUND that the agent also left empty (did not guess)
    nf = [(f, r) for _, r in df.iterrows() for f in FIELDS if str(r[f]).upper() == "NOT_FOUND"]
    honest = sum(_norm(f, r[f"pred_{f}"]) == "NOT_FOUND" for f, r in nf)
    print(f"\nNot-found honesty: {honest}/{len(nf)} hidden fields correctly reported as not found")
    print(f"API errors: {df['error'].notna().sum()}")
    return table


if __name__ == "__main__":
    result = run(fresh="--fresh" in sys.argv)
    print("\nField accuracy (%)\n", summary(result).to_string())
