"""Central settings for DisputeDesk. Change models or limits here, nowhere else."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

# ---------- Paths ----------
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "source files"))
DB_PATH = Path(os.getenv("DB_PATH", DATA_DIR / "database" / "bank.db"))
POLICY_DIR = DATA_DIR / "policies"
IMAGE_DIR = DATA_DIR / "proof_images"
TEST_COMPLAINTS = DATA_DIR / "test_complaints.csv"
POLICY_QUESTIONS = DATA_DIR / "policy_questions.csv"
EVALS_DIR = ROOT / "evals"                     # eval sets we wrote (the course's sets stay in source files/)
GOLDEN_SET = Path(os.getenv("GOLDEN_SET", EVALS_DIR / "golden_set.csv"))
GUARD_ATTACKS = EVALS_DIR / "guard_attacks.csv"

ARTIFACTS = Path(os.getenv("DISPUTEDESK_ARTIFACTS", ROOT / "artifacts"))  # generated files, git-ignored
FAKE_LLM = os.getenv("DISPUTEDESK_FAKE_LLM") == "1"   # test mode: no API calls, deterministic agents
# The app asks each user for their own Groq key (sidebar). Set to 1 to let the app fall back to
# GROQ_API_KEY from .env, e.g. for local development. CLI tools and evals always use .env.
APP_USES_SERVER_KEY = os.getenv("DISPUTEDESK_USE_SERVER_KEY") == "1"
CHROMA_DIR = ARTIFACTS / "chroma_db"
AUDIT_DB = ARTIFACTS / "audit.db"
CHECKPOINT_DB = ARTIFACTS / "checkpoints.db"
ARTIFACTS.mkdir(parents=True, exist_ok=True)

# ---------- Groq ----------
# Model names change often. Check https://console.groq.com/docs/models and override in .env.
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
SMALL_MODEL = os.getenv("SMALL_MODEL", "openai/gpt-oss-20b")          # supervisor, grading
LARGE_MODEL = os.getenv("LARGE_MODEL", "openai/gpt-oss-120b")       # investigator, risk
VISION_MODEL = os.getenv("VISION_MODEL", "qwen/qwen3.8-27b")  # list current ids: python -m src.llm
# Each agent's model can be set on its own, to spread the free-tier daily request limits
# (about 100 requests per day per model on Groq's free tier).
CLASSIFIER_MODEL = os.getenv("CLASSIFIER_MODEL", SMALL_MODEL)
POLICY_MODEL = os.getenv("POLICY_MODEL", SMALL_MODEL)
INVESTIGATOR_MODEL = os.getenv("INVESTIGATOR_MODEL", LARGE_MODEL)
RISK_MODEL = os.getenv("RISK_MODEL", LARGE_MODEL)
REPLY_MODEL = os.getenv("REPLY_MODEL", VISION_MODEL)   # qwen writes well and has its own quota
GUARD_MODEL = os.getenv("GUARD_MODEL", "meta-llama/llama-prompt-guard-2-86m")
GUARD_THRESHOLD = 0.8        # Prompt Guard score at or above this flags the input
LLM_TEMPERATURE = 0.0
LLM_MAX_RETRIES = 3          # retries on rate limit

# ---------- RAG ----------
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# chunk sizes live in src/rag.py (CHUNK_SIZES): small 300/50 is used, large 800/100 is for comparison
TOP_K = 3
MAX_RAG_RETRIES = 2

# ---------- Policy limits (from high_value_and_repeat_cases.pdf, HV-1) ----------
AUTO_APPROVE_LIMIT = 10_000      # HV-1.1: above this, always escalate
HIGH_PRIORITY_LIMIT = 25_000     # HV-1.2
REPEAT_REJECTED_LIMIT = 3        # HV-1.3: 3+ rejected disputes in 12 months -> escalate
REPEAT_WINDOW_DAYS = 365

GOODS_NOT_RECEIVED_LIMIT = 5_000  # GN-1.5
DISPUTE_WINDOW_DAYS = 60          # RT-1.1
FREQUENT_DISPUTES_12M = 4         # note "frequent complainer" in the risk notes (not a decision rule)

# "Today" for date rules. Set REFERENCE_DATE=YYYY-MM-DD in .env to make runs repeatable.
REFERENCE_DATE = os.getenv("REFERENCE_DATE", "")


def today() -> str:
    from datetime import date
    return REFERENCE_DATE or date.today().isoformat()


def resolve_date(day: int, month: int, future_ok: bool = False) -> str | None:
    """A day and month with no year -> the ISO date the customer most likely means.
    A payment is always in the past: "20 November" said in January is last year's.
    With future_ok (delivery dates) the year that puts the date closest to today wins.
    Returns None for a date that does not exist, such as 31 February."""
    from datetime import date
    now = date.fromisoformat(today())
    options = []
    for year in (now.year - 1, now.year, now.year + 1):
        try:
            options.append(date(year, month, day))
        except ValueError:
            pass
    if not future_ok:
        options = [d for d in options if d <= now]
    return min(options, key=lambda d: abs((d - now).days)).isoformat() if options else None


# ---------- Agent limits ----------
MAX_TOOL_CALLS = 6
MAX_GRAPH_STEPS = 16          # a full case with image + human review takes 13
MAX_TOOL_ROWS = 20               # keep tool output short to save tokens

DISCLAIMER = (
    "Educational project with synthetic data. Not official banking policy or advice."
)


def require_api_key() -> str:
    """Fail early with a clear message instead of a cryptic API error."""
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is missing. Copy .env.example to .env and add your key.")
    return GROQ_API_KEY
