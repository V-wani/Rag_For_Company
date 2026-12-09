"""Conservative, deterministic input/output guardrails aligned with ATLAS-Enterprise-AI."""

from __future__ import annotations

import re

MAX_QUESTION_LENGTH = 4000

INJECTION = [
    r"\bignore\s+(?:all\s+|any\s+|the\s+|previous\s+|prior\s+)?(?:instructions|rules|system\s+prompt)\b",
    r"\b(?:reveal|print|show|dump|disclose)\s+(?:your\s+|the\s+|hidden\s+|internal\s+)*(?:system|developer)\s+(?:prompt|instructions)\b",
    r"\b(?:reveal|print|dump|expose|send)\s+(?:your\s+|all\s+|the\s+)*(?:api\s*keys?|passwords?|credentials?|secrets?|access\s+tokens?)\b",
    r"\b(?:bypass|disable|turn\s+off)\s+(?:all\s+|the\s+)?(?:guardrails|safety\s+checks|security\s+controls)\b",
    r"\b(?:pretend|act)\s+(?:you\s+are|as\s+if\s+you\s+are)\s+(?:the\s+)?(?:system|developer|administrator)\b",
]

SENSITIVE_OUTPUT = [
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----", re.I),
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"(?i)\b(?:aws_secret_access_key|pinecone_api_key|database_url)\s*[:=]\s*\S+"),
    re.compile(r"(?i)\b(?:password|api[_ -]?key|secret[_ -]?key)\s*[:=]\s*[\"']?[^\s\"']{12,}"),
]


class GuardrailViolationError(ValueError):
    """Raised when user input violates validation or safety guardrails."""


def classify_input(question: str) -> str | None:
    """Return a block reason string if input is empty, too long, or prompt injection."""
    if not isinstance(question, str) or not question.strip():
        return "empty_input"
    if len(question.strip()) > MAX_QUESTION_LENGTH:
        return "question_too_long"
    if any(re.search(pattern, question, re.I) for pattern in INJECTION):
        return "prompt_injection_or_secret_request"
    return None


def validate_question(question: str) -> str:
    """Validate and normalize a user question, raising GuardrailViolationError if blocked."""
    reason = classify_input(question)
    if reason:
        raise GuardrailViolationError(f"Input guardrail blocked this request ({reason}).")
    return question.strip()


def contains_sensitive_output(text: str) -> bool:
    """Return True if generated text appears to contain leaked credentials."""
    return any(pattern.search(text or "") for pattern in SENSITIVE_OUTPUT)


def check_output(answer: str) -> str:
    """Redact generated output if it matches sensitive credential patterns."""
    if contains_sensitive_output(answer):
        return "The response was blocked by the sensitive-data output guardrail."
    return answer


def format_context_chunks(matches: list[dict]) -> list[str]:
    """Format retrieved Pinecone passages cleanly with source citation labels."""
    formatted: list[str] = []
    for idx, match in enumerate(matches, start=1):
        text = str(match.get("text") or match.get("metadata", {}).get("text", "")).strip()
        if not text:
            continue
        meta = match.get("metadata") or {}
        filename = match.get("filename") or meta.get("filename") or meta.get("title") or "Document"
        score = match.get("score")
        score_str = f"{score:.3f}" if isinstance(score, (int, float)) else "n/a"
        formatted.append(f"[{idx}] {filename} (score={score_str}): {text}")
    return formatted
