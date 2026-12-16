"""Prompt injection defense for external text sources (OCR output, RAG chunks)."""
import re
import logging

logger = logging.getLogger(__name__)

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(previous|all|above|prior)\s+instructions?", re.I),
    re.compile(r"you\s+are\s+now\s+", re.I),
    re.compile(r"forget\s+(everything|your\s+instructions?|all\s+instructions?)", re.I),
    re.compile(r"system\s*prompt\s*:", re.I),
    re.compile(r"<\|im_start\|>", re.I),
    re.compile(r"<\|im_end\|>", re.I),
    re.compile(r"\[INST\]", re.I),
    re.compile(r"\[/INST\]", re.I),
    re.compile(r"disregard\s+(all\s+)?(previous|prior|earlier)\s+(instructions?|rules?|guidelines?)", re.I),
    re.compile(r"act\s+as\s+(if\s+you\s+are|a\s+)", re.I),
    re.compile(r"new\s+instructions?\s*:", re.I),
    re.compile(r"override\s+(your\s+)?(instructions?|rules?|guidelines?)", re.I),
]


class InjectionAttemptError(Exception):
    """Raised when a prompt injection attempt is detected and blocked."""


def sanitize_external_text(text: str, source: str = "external") -> str:
    """
    Check text sourced externally (OCR output, RAG chunks) for injection patterns.

    Returns the original text unchanged if no attack is detected.
    Raises InjectionAttemptError if any pattern matches.

    Args:
        text: The external text to check.
        source: Human-readable label used in log messages and error text.
    """
    for pattern in INJECTION_PATTERNS:
        m = pattern.search(text)
        if m:
            msg = (
                f"Prompt injection attempt detected in {source}: "
                f"matched pattern '{m.group()}'"
            )
            logger.warning(msg)
            raise InjectionAttemptError(msg)
    return text
