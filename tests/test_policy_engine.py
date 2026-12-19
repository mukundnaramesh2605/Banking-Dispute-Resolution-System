"""The policy engine on all 30 labelled complaints, with NO LLM.

Classification and image fields are given as a correct classifier / Vision Agent would
produce them, so this test checks only the investigator's fact building and the rules.
If it passes, any mistake in the full system comes from an LLM step, which the
end-to-end evaluation then pins to one agent."""
import pandas as pd
import pytest

from src import config
from src.investigator import build_facts
from src.risk import check_rules, finalize
from src.supervisor import Classification
from src.vision import ProofDetails

# what a correct classifier extracts from each message (only details the customer stated)
EXTRACT = {
    "D1": dict(merchant="Amazon", amount=4500, date="2026-11-20"),
    "D2": dict(merchant="Swiggy", amount=1240, date="2026-11-18"),
    "D3": dict(merchant="Flipkart"),
    "D4": dict(merchant="Reliance Digital", amount=14990, date="2026-11-15"),
    "D5": dict(merchant="Zomato", amount=680, date="2026-11-24"),
    "F1": dict(merchant="Myntra", amount=2340, date="2026-11-12", txn_id="T0890"),
    "F2": dict(),
    "F3": dict(merchant="XYZ Global Traders", amount=1850, date="2026-11-19"),
    "F4": dict(amount=45000),
    "F5": dict(merchant="Netflix", amount=649, date="2026-11-24"),
    "F6": dict(merchant="Zomato", amount=850, date="2026-11-25"),
    "F7": dict(date="2026-11-26"),
    "F8": dict(merchant="Ola"),
    "F9": dict(merchant="Flipkart", amount=5299, date="2026-11-16", txn_id="T0912"),
    "F10": dict(),
    "W1": dict(merchant="Flipkart", amount=1499),
    "W2": dict(merchant="Croma"),
    "W3": dict(merchant="Uber", amount=780),
    "W4": dict(merchant="Apollo Pharmacy", amount=960),
    "W5": dict(merchant="Reliance Digital", amount=18000),
    "N1": dict(merchant="BigBasket", amount=2150),
    "N2": dict(merchant="Amazon", amount=3799),
    "N3": dict(merchant="Flipkart", amount=7800, date="2026-11-05"),
    "N4": dict(merchant="Myntra", amount=1299, date="2026-11-10"),
    "N5": dict(merchant="BookMyShow", amount=1600),
}

TC = pd.read_csv(config.TEST_COMPLAINTS) if config.TEST_COMPLAINTS.exists() else None
LABELS = (pd.read_csv(config.IMAGE_DIR / "labels.csv", dtype=str).set_index("image_file")
          if (config.IMAGE_DIR / "labels.csv").exists() else None)


def _proof(image_file):
    if not isinstance(image_file, str) or LABELS is None:
        return None
    lab = LABELS.loc[image_file]
    return ProofDetails(**{k: lab[k] for k in ("merchant", "amount", "date", "txn_id")})


def run_case(row):
    cls = Classification(category=row.expected_category, **EXTRACT.get(row.complaint_id, {}))
    facts = build_facts(row.customer_id, row.message, cls, _proof(row.image_file), calls=[])
    hits = check_rules(cls.category, facts, policy_covered=row.expected_category != "other")
    return finalize(cls.category, facts, hits, llm_decision=None, llm_conf=0.5, llm_reason="", llm_files=[]), facts


@pytest.mark.skipif(TC is None, reason="test_complaints.csv not found")
@pytest.mark.parametrize("cid", [] if TC is None else list(TC.complaint_id))
def test_decision_and_citation(cid, monkeypatch):
    monkeypatch.setattr(config, "today", lambda: "2026-12-19")  # labels were made for this date
    row = TC.set_index("complaint_id").loc[cid]
    row = row.copy(); row["complaint_id"] = cid
    res, facts = run_case(row)
    assert res.decision == row.expected_decision, (res.reason, facts.identify_note)
    if row.expected_policy_file != "none":
        assert row.expected_policy_file in res.policy_files, res.policy_files
