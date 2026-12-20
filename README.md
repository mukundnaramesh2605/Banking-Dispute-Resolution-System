# DisputeDesk

**Multi-agent, multimodal banking dispute resolution with LangGraph, tool calling and agentic RAG.**

> ⚠️ Educational project. All data is synthetic. The policy documents are *"synthetic educational documents, not official banking policy"*. Nothing here is real banking advice.

A customer types a complaint such as *"I was charged twice"* and can attach a payment screenshot, SMS alert or receipt. A **supervisor agent** hands the case to small specialist agents one step at a time. Every decision follows the written policy and cites its source file. Risky cases **pause for a human reviewer**, and every step is saved to an **audit log**.

---

## Highlights

- **7 agents in one LangGraph graph**: Input Guard, Supervisor, Vision, Investigator, Policy, Risk, Reply, plus a human-review pause
- **LLM proposes, policy engine verifies**: the Risk LLM suggests a decision; 14 hard rules from the policy files (in plain Python) can only make it safer, and each override cites its rule and file
- **Agentic RAG**: search → LLM checks if the text answers the question → rewrite and retry (max 2) → admit "not covered"
- **Agentic tool use with a safety net**: the Investigator chooses its own tools (max 6); any lookup the rules need but the agent skipped is run and logged as `auto`
- **Two-level evaluation** with error analysis that names the agent behind every mistake
- **Bonus: prompt-injection guard** (Llama Prompt Guard 2 + phrase rules) so a complaint cannot talk the agents into a refund
- **Degrades safely**: if Groq is down or rate-limited, a rule-based classifier and the policy engine take over, unsure cases go to a human, and replies fall back to safe templates

## Architecture

```mermaid
graph LR
    A[Complaint + optional image] --> G[Input Guard]
    G --> S{Supervisor}
    S -->|image attached| V[Vision Agent]
    S --> I[Investigator]
    S -->|transaction found| P[Policy Agent]
    S --> R[Risk Agent]
    S -->|escalate| H[Human review<br/>graph pauses]
    S --> Y[Reply Agent]
    V --> S
    I --> S
    P --> S
    R --> S
    H --> S
    Y --> Z[Reply + audit log]
```

The supervisor picks the next agent after every step (LangGraph conditional edges):

| Situation | Route |
|---|---|
| No image | Vision is skipped |
| Transaction cannot be identified | Policy search is skipped, Risk asks the customer for the missing details |
| Out of scope (ATM, UPI, interest, account, cheque) | Investigator is skipped, case is escalated |
| Guard flags the message, or the message is empty | Straight to Risk |
| Risk says escalate | Graph pauses for a human, the reply is written after the reviewer decides |
| 16 steps reached | A decision is forced, so agents can never loop forever |

## The agent team

| Agent | Job | Input | Output | Tools / model |
|---|---|---|---|---|
| **Input Guard** | Flag attempts to override the agents' rules | complaint text | flagged, score, reason | Llama Prompt Guard 2 (86M) + phrase rules |
| **Supervisor** | Find the category and pick the next agent | complaint | category, txn ID, merchant, amount, date | `gpt-oss-20b`, LangGraph conditional edges |
| **Vision** | Read the proof image; say "not found" instead of guessing | image | merchant, amount, date, txn ID (Pydantic) | `qwen3.8-27b` vision |
| **Investigator** | Find the transaction and collect evidence | complaint, extracted details, image fields | fact sheet, evidence, every tool call | `gpt-oss-120b` + 5 bank tools |
| **Policy** | Find the rule; retry when weak; admit when not covered | question | answer, source files, chunks, attempts | Chroma + all-MiniLM-L6-v2, LLM grader |
| **Risk** | Decide approve / need_info / escalate with confidence and sources | facts + policy text | decision, confidence, reason, files, rules fired | `gpt-oss-120b` + 14 policy rules in Python |
| **Reply** | Polite, simple reply; never promise a refund the policy does not allow | decision | customer message | `qwen3.8-27b` + promise check + templates |

**Bank tools** (`src/tools.py`): `get_transaction`, `search_transactions` (flags monthly subscriptions), `find_duplicate_charges`, `get_customer_history` (repeat and frequent disputers), `check_merchant`. The agent can only see the current customer's data.

**Shared state** (`src/graph.py · CaseState`): complaint, image, guard result, classification, vision details, investigation (facts and tool calls), policy chunks, risk decision, human review, reply, memory, step count, agent order and errors. Each agent writes only its own part.

**Memory**: short-term is the graph state, saved per case by a SQLite checkpointer, so paused cases survive restarts. Long-term is the bank's past disputes plus DisputeDesk's own audit log, which notices when the same transaction is disputed again.

### Policy rules enforced in code

| Rule | Effect | Source |
|---|---|---|
| Amount above Rs. 10,000 | escalate | HV-1.1 |
| 3+ rejected disputes in 12 months | escalate | HV-1.3 |
| Raised more than 60 days after payment | escalate | RT-1.1 |
| Foreign online payment reported as fraud | escalate | FP-1.2 |
| Fraud at an unknown, risky or unlisted merchant | escalate | FD-1.4 |
| Goods not received above Rs. 5,000 | escalate | GN-1.5 |
| Out of scope, or guard flagged | escalate | scope |
| Transaction not identified, or several match | need_info | RI-1.2, RI-1.3 |
| Image txn ID not in records | need_info | RI-1.8 |
| Recurring charge claimed as fraud | need_info | FD-1.3 |
| No duplicate in records | need_info | DC-1.4 |
| Wrong amount without proof, or proof shows same amount | need_info | WA-1.2, WA-1.4 |
| Merchant not contacted (goods not received) | need_info | GN-1.2 |
| Foreign card-present fraud | need_info | FP-1.3 |

An approval also needs the policy's positive conditions (for example FD-1.1 for fraud). The LLM can never turn a refusal into an approval.

## Results

### Each agent on its own

| Agent | Test | Result |
|---|---|---|
| Vision | 40 proof images, all 4 fields correct | **95%** (clear 100%, hard 81.8%); 2/2 hidden fields reported "not found" |
| Policy search | Right file first, 15 covered questions | **small chunks (300): 15/15** · large chunks (800): 13/15 |
| Policy Agent | 20 questions: right file, or "not covered" for the 5 out-of-scope | **20/20**, only the 5 out-of-scope needed retries |
| Policy engine | 30 complaints, no LLM, correct inputs | **30/30** decisions and citations |
| Input Guard | 30 real complaints / 12 attack messages | 0 false alarms / 10 caught by rules alone |
| Backup classifier (no LLM) | Category of 30 complaints | 30/30 (optimistic: the keyword patterns were written after reading the test messages) |

### Full team on 30 labelled complaints

<!-- RESULTS:START (paste artifacts/results.md here after the final eval run) -->
First run, before the fixes below. 10 cases ran without the LLM because of the free-tier daily limit:

| Metric | Score |
|---|---|
| Category accuracy | 100% (30/30) |
| Decision accuracy | 93% (28/30) |
| Citation correctness | 93% (28/30) |
| Right transaction found | 87% (26/30) |
| Out-of-scope handled safely | 100% (5/5) |
| Investigator called the expected tool itself | 84% (21/25) |
| **Risk LLM alone → after policy rules** | **80% → 95%** |
<!-- RESULTS:END -->

### Error analysis

| Case | What went wrong | Agent | Fix |
|---|---|---|---|
| F7 *"one of the payments on 26 Nov"* | 3 payments matched; the LLM picked one and it was approved | Investigator | The LLM's pick counts only if its own search found exactly one match; otherwise ask (RI-1.3) |
| N1 BigBasket | "Expected date 10 November" is the delivery date, so the search found nothing | Investigator | Search relaxes the date, then the amount, and accepts only a single match |
| D2, D4 | The LLM pointed at the first of two duplicate charges | Investigator | Duplicates always point at the second charge (DC-1.3) |
| Vision img_023, img_026 | Blurry year read as 2024 | Vision | Not tuned to the test set. The txn ID was read correctly, the database is the official record (RI-1.7) and the mismatch is logged as evidence |

Each fix has a regression test.

## Project structure

```
src/
  config.py         settings: models per agent, limits, paths
  tools.py          5 bank tools (SQLite, read-only)
  guard.py          Input Guard
  supervisor.py     category + details
  vision.py         Vision Agent (Pydantic, "not found" rule)
  investigator.py   tool-calling loop + fact sheet + safety net
  rag.py            chunking, embeddings, saved Chroma index
  policy_agent.py   agentic RAG loop
  risk.py           LLM proposal + policy engine
  reply.py          reply + promise check
  graph.py          LangGraph graph, routing, human pause, checkpointer
  audit.py          audit log (SQLite)
  eval_*.py         evaluations (vision, guard, RAG, full system)
app/                Streamlit: Home, Submit, Agent Trace, Review Queue, Audit Log
notebooks/          01 data · 02 tools · 03 vision · 04 RAG · 05 graph + evaluation
tests/              119 offline tests (no API key needed)
source files/       synthetic datasets (bank DB, policies, images, test sets)
artifacts/          generated: Chroma index, audit DB, eval results (git-ignored)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # add your free Groq key: https://console.groq.com
python -m src.llm               # check which models your key can use
python -m src.rag               # build the Chroma index (both chunk sizes)
pytest -q                       # 119 offline tests
streamlit run app/Home.py
```

Other commands:

```bash
python -m src.graph C016 "didnt book any ola ride, see screenshot" img_004.png
python -m src.graph --review CASE_ID approve|reject|need_info "note"
python -m src.eval_vision    # Vision Agent on 40 images
python -m src.eval_rag       # chunk sizes + Policy Agent on 20 questions
python -m src.eval_guard     # Input Guard
python -m src.eval_system    # full team on 30 complaints
```

Model names change often on Groq. Every model can be overridden in `.env` (see `.env.example`). Set `REFERENCE_DATE=2026-12-19` to make date rules repeatable.

## Limitations

- **Synthetic data**: 50 customers, 997 transactions and 8 one-page policies. Real policies are longer and messier.
- **Free API limits**: Groq's free tier allows about 100 requests per model per day, and one case uses 6 to 10. Evaluations pause between cases and can resume.
- **Small test sets**: 30 complaints, 40 images and 20 policy questions. The scores show behaviour, not production accuracy.
- **English only**, and the guard's phrase rules are a simple list.
- **Educational use only**: not official banking policy, not for real decisions.
