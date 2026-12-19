"""Vision Agent: reads a proof image (SMS alert, payment screenshot, receipt) with a Groq
vision model and returns clean fields. A field that cannot be read is None ("not found");
the agent must never guess."""
from __future__ import annotations

import base64
import difflib
import io
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

from src import config

ALLOWED_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
MAX_BYTES = 4 * 1024 * 1024  # Groq base64 image limit
NOT_FOUND_WORDS = {"", "none", "null", "not found", "not_found", "n/a", "na", "unknown", "unreadable"}


# ---------- Output schema ----------
class ProofDetails(BaseModel):
    """Fields read from one proof image. None means 'not found'."""

    merchant: Optional[str] = Field(None, description="Shop or company that was paid")
    amount: Optional[float] = Field(None, description="Amount paid in rupees (receipt TOTAL)")
    date: Optional[str] = Field(None, description="Payment date as YYYY-MM-DD")
    txn_id: Optional[str] = Field(None, description="Transaction ID like T0950")
    image_type: Optional[Literal["sms_alert", "payment_screenshot", "receipt", "other"]] = None
    readable: bool = Field(True, description="False if the image is too blurry or dark to read")
    notes: str = Field("", description="Short note on anything unclear")

    @field_validator("merchant", "date", "txn_id", "image_type", mode="before")
    @classmethod
    def _blank_to_none(cls, v):
        if v is None or (isinstance(v, str) and v.strip().lower() in NOT_FOUND_WORDS):
            return None
        return v.strip() if isinstance(v, str) else v

    @field_validator("amount", mode="before")
    @classmethod
    def _parse_amount(cls, v):
        if v is None or isinstance(v, (int, float)):
            return v
        s = str(v).strip()
        if s.lower() in NOT_FOUND_WORDS:
            return None
        s = re.sub(r"(?i)rs\.?|inr|₹|,|\s", "", s)
        m = re.search(r"\d+(\.\d+)?", s)
        return float(m.group()) if m else None

    @field_validator("date")
    @classmethod
    def _parse_date(cls, v):
        if v is None:
            return None
        for fmt in ("%Y-%m-%d", "%d-%b-%Y", "%d %b %Y", "%d/%m/%Y", "%d-%m-%Y", "%b %d, %Y", "%d %B %Y"):
            try:
                return datetime.strptime(v, fmt).date().isoformat()
            except ValueError:
                continue
        return None  # unparseable dates ("Today 10:42") count as not found

    @field_validator("txn_id")
    @classmethod
    def _parse_txn(cls, v):
        if v is None:
            return None
        m = re.search(r"T\s?(\d{4})", v.upper())
        return f"T{m.group(1)}" if m else None

    def missing_fields(self) -> list[str]:
        return [f for f in ("merchant", "amount", "date", "txn_id") if getattr(self, f) is None]

    def display(self) -> dict:
        """For the UI: show 'not found' instead of None."""
        d = self.model_dump()
        return {k: ("not found" if v is None else v) for k, v in d.items()}


PROMPT = """You read payment proof images for a bank dispute team.
Return ONLY a JSON object with these keys:
merchant, amount, date, txn_id, image_type, readable, notes

Rules:
- merchant: the shop or company that was paid (not the bank name, not "SYNTHETIC BANK").
- amount: the amount debited or the receipt TOTAL. Not a single line item. Number only.
- date: the payment date printed on the image, as YYYY-MM-DD. Words like "Today" or a
  time alone are NOT a date: return null.
- txn_id: the transaction ID, usually like T0950. A card number such as "ending 5965" or
  "XXXX 9253" is NOT a transaction ID.
- image_type: one of sms_alert, payment_screenshot, receipt, other.
- readable: false if the image is too blurry, dark or cut off to read with confidence.
- If you cannot read a field clearly, return null for it. Never guess or fill in a value.
- notes: one short sentence on anything unclear, else "".
"""


# ---------- Helpers ----------
def _merchant_list() -> list[str]:
    from src.tools import _rows

    return [r["merchant"] for r in _rows("SELECT merchant FROM merchants")]


def canonical_merchant(name: Optional[str]) -> Optional[str]:
    """Map 'APOLLO PHARMACY' or 'Flipkart Pvt' to the bank's spelling when it is a close match."""
    if not name:
        return None
    names = _merchant_list()
    lower = {n.lower(): n for n in names}
    key = name.strip().lower()
    if key in lower:
        return lower[key]
    for n in names:  # "Flipkart Internet Pvt Ltd" contains "flipkart"
        if n.lower() in key:
            return n
    match = difflib.get_close_matches(key, lower.keys(), n=1, cutoff=0.8)
    return lower[match[0]] if match else name.strip()


def validate_image(data: bytes, filename: str) -> Optional[str]:
    """Return an error message, or None if the file is a usable image."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_TYPES:
        return f"Unsupported file type '{ext}'. Please upload PNG, JPG or WEBP."
    if not data:
        return "The uploaded file is empty."
    if len(data) > MAX_BYTES:
        return "Image is larger than 4 MB. Please upload a smaller image."
    try:
        from PIL import Image

        Image.open(io.BytesIO(data)).verify()
    except Exception:
        return "The file could not be opened as an image."
    return None


def parse_model_json(text: str) -> dict:
    """Pull the JSON object out of the model's reply, even if it adds extra words."""
    text = re.sub(r"<think>.*?(</think>|$)", "", text or "", flags=re.S)  # drop reasoning text
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("No JSON object in model reply")
    return json.loads(m.group())


# ---------- Agent ----------
def extract_proof(image: str | Path | bytes, filename: str | None = None, llm=None) -> dict:
    """Run the Vision Agent on one image.

    Returns {"ok": bool, "details": ProofDetails | None, "error": str | None, "raw": str}.
    """
    if isinstance(image, (str, Path)):
        path = Path(image)
        filename = filename or path.name
        if not path.exists():
            return {"ok": False, "details": None, "error": f"Image not found: {path.name}", "raw": ""}
        data = path.read_bytes()
    else:
        data, filename = image, filename or "upload.png"

    err = validate_image(data, filename)
    if err:
        return {"ok": False, "details": None, "error": err, "raw": ""}

    if llm is None:
        from src.llm import get_llm

        llm = get_llm(config.VISION_MODEL)

    from langchain_core.messages import HumanMessage

    b64 = base64.b64encode(data).decode()
    mime = ALLOWED_TYPES[Path(filename).suffix.lower()]
    msg = HumanMessage(
        content=[
            {"type": "text", "text": PROMPT},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
        ]
    )
    raw = ""
    try:
        raw = llm.invoke([msg]).content
        details = ProofDetails(**parse_model_json(raw))
    except Exception as e:  # rate limit after retries, bad JSON, etc.
        return {"ok": False, "details": None, "error": f"Could not read the image: {e}", "raw": raw}

    details.merchant = canonical_merchant(details.merchant)
    return {"ok": True, "details": details, "error": None, "raw": raw}
