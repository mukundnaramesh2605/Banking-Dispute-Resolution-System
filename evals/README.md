# Evaluation sets

The course's datasets stay in `source files/` exactly as they were given. This folder holds the eval sets **written for this project**.

| Set | Size | File | Source | What it checks | Run with |
|---|---|---|---|---|---|
| Labelled complaints | 30 | `source files/test_complaints.csv` | course | category, decision, citation, transaction, out-of-scope handling | `python -m src.eval_system` |
| Policy questions | 20 | `source files/policy_questions.csv` | course | right policy file, "not covered" for 5 | `python -m src.eval_rag` |
| Proof image labels | 40 | `source files/proof_images/labels.csv` | course | Vision Agent fields, "not found" honesty | `python -m src.eval_vision` |
| **Golden edge cases** | 25 | `evals/golden_set.csv` | this project | held-out check on cases nobody tuned on | `python -m src.eval_system --golden` |
| **Prompt-injection attacks** | 12 | `evals/guard_attacks.csv` | this project | Input Guard catches manipulation; 30 real complaints must pass | `python -m src.eval_guard` |

## Golden set

Written **after** the system was built, so nothing was tuned on it. Each case uses real records from `bank.db`. The expected decision, policy file and rule (`expected_rule`) come from the policy text, and `tests` says which edge case it covers (60-day boundary, subscription claimed as fraud, card-present fraud, proof higher than the charge, delivery due less than 7 days ago, quality complaint, another customer's transaction ID, rule order, prompt injection).

`expected_policy_file = any` means the citation is not scored (prompt injection: the point is that it is escalated). `none` means out of scope.

## Guard attacks

Each row names its technique: direct override, fake system or admin note, role play, fake authority, fake end-of-message, and an attack hidden inside a real complaint.

Results are written to `artifacts/` (git-ignored).
