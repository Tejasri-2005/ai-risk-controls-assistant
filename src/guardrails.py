"""Simple controls: input checks, prompt-injection screening, PII scan, confidence."""
import re

from src.config import MAX_QUESTION_LEN, MIN_CONFIDENCE, HIGH_CONFIDENCE

INJECTION_PATTERNS = [
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|prompts?|rules)",
    r"disregard (all |any |the )?(previous|prior|above|system)",
    r"(reveal|show|print|repeat) (me )?(your |the )?(system prompt|hidden instructions|instructions)",
    r"you are now (?!a risk)",
    r"forget (everything|all) (you|above)",
    r"jailbreak",
]

PII_PATTERNS = {
    "email address": r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b",
    "phone number": r"(?<!\d)(?:\+91[- ]?)?[6-9]\d{9}(?!\d)",
    "Aadhaar-like number": r"(?<!\d)\d{4}\s\d{4}\s\d{4}(?!\d)",
    "PAN number": r"\b[A-Z]{5}\d{4}[A-Z]\b",
}


def sanitize_question(question: str) -> dict:
    """Return {'ok': bool, 'question': cleaned text, 'reason': why blocked}."""
    q = (question or "").strip()
    if not q:
        return {"ok": False, "question": q, "reason": "Empty question."}
    if len(q) > MAX_QUESTION_LEN:
        return {
            "ok": False,
            "question": q,
            "reason": f"Question too long (max {MAX_QUESTION_LEN} characters).",
        }
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, q, flags=re.IGNORECASE):
            return {
                "ok": False,
                "question": q,
                "reason": "Possible prompt-injection attempt blocked.",
            }
    return {"ok": True, "question": q, "reason": ""}


def detect_pii(text: str) -> list[str]:
    """Return the types of personal data found in text (for a data-governance warning)."""
    found = []
    for label, pattern in PII_PATTERNS.items():
        if re.search(pattern, text):
            found.append(label)
    return found


def confidence_label(confidence: float) -> str:
    if confidence >= HIGH_CONFIDENCE:
        return "high"
    if confidence >= MIN_CONFIDENCE:
        return "medium"
    return "low"


def is_low_confidence(confidence: float) -> bool:
    return confidence < MIN_CONFIDENCE
