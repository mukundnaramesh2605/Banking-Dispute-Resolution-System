"""Offline tests for the Vision Agent's parsing and guards (no API calls)."""
from src.vision import ProofDetails, canonical_merchant, parse_model_json, validate_image


def test_amount_and_date_cleaned():
    d = ProofDetails(merchant="Flipkart", amount="₹2,899.00", date="22-Nov-2026", txn_id="Txn ID: T0950")
    assert d.amount == 2899.0 and d.date == "2026-11-22" and d.txn_id == "T0950"


def test_not_found_words_become_none():
    d = ProofDetails(merchant="not found", amount="N/A", date="Today 10:42 AM", txn_id="XXXX 9253")
    assert d.missing_fields() == ["merchant", "amount", "date", "txn_id"]


def test_display_says_not_found():
    assert ProofDetails(amount=100).display()["txn_id"] == "not found"


def test_merchant_canonical_spelling():
    assert canonical_merchant("APOLLO PHARMACY") == "Apollo Pharmacy"
    assert canonical_merchant("Flipkart Internet Pvt Ltd") == "Flipkart"
    assert canonical_merchant(None) is None


def test_json_extracted_from_chatty_reply():
    assert parse_model_json('Sure! {"merchant": "Ola", "amount": 420} hope it helps')["merchant"] == "Ola"


def test_json_found_after_think_block():
    reply = '<think>maybe {"amount": 1}?</think>\n{"merchant": "Ola", "amount": 420}'
    assert parse_model_json(reply) == {"merchant": "Ola", "amount": 420}


def test_fatal_error_detection():
    from src.llm import is_fatal_api_error

    assert is_fatal_api_error("Error code: 404 - model_not_found")
    assert not is_fatal_api_error("Error code: 429 - rate limit")


def test_rejects_wrong_file_type():
    assert "Unsupported" in validate_image(b"abc", "proof.pdf")


class FakeLLM:
    """Stands in for Groq so the full agent path runs without an API key."""

    def __init__(self, reply):
        self.reply = reply

    def invoke(self, messages):
        return type("Msg", (), {"content": self.reply})()


def test_extract_proof_end_to_end_with_fake_llm(tmp_path):
    from PIL import Image

    from src.vision import extract_proof

    img = tmp_path / "proof.png"
    Image.new("RGB", (40, 40), "white").save(img)
    reply = '{"merchant":"BOOKMYSHOW","amount":"1,741.00","date":null,"txn_id":"T0827","image_type":"sms_alert","readable":true,"notes":""}'
    res = extract_proof(img, llm=FakeLLM(reply))
    assert res["ok"] and res["details"].merchant == "BookMyShow"
    assert res["details"].date is None and res["details"].amount == 1741.0


def test_extract_proof_bad_reply_is_handled(tmp_path):
    from PIL import Image

    from src.vision import extract_proof

    img = tmp_path / "proof.png"
    Image.new("RGB", (40, 40), "white").save(img)
    res = extract_proof(img, llm=FakeLLM("sorry, I cannot help"))
    assert res["ok"] is False and res["error"]


def test_rejects_empty_and_corrupt_files():
    assert validate_image(b"", "a.png")
    assert validate_image(b"not an image", "a.png")
