import re
from fastapi import Header, HTTPException, status
from app.core.config import get_settings

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.I),
    re.compile(r"system\s*prompt\s*:", re.I),
    re.compile(r"you\s+are\s+now\s+", re.I),
    re.compile(r"<\s*/?\s*(system|assistant|tool_call)\s*>", re.I),
    re.compile(r"override\s+(system|safety|policy)\s+rules?", re.I),
]


def sanitize_untrusted_text(text: str) -> tuple[str, bool]:
    """Neutralize prompt-injection patterns in retrieved document text.

    Returns (sanitized_text, injection_detected).
    """
    detected = False
    cleaned = text
    for pattern in INJECTION_PATTERNS:
        if pattern.search(cleaned):
            detected = True
            cleaned = pattern.sub("[REDACTED_INSTRUCTION_LIKE_TEXT]", cleaned)
    return cleaned, detected


def wrap_untrusted_evidence(evidence_id: str, doc_id: str, text: str) -> str:
    """Wrap document text in explicit untrusted-data delimiters for LLM prompts."""
    sanitized, _ = sanitize_untrusted_text(text)
    return (
        f'<untrusted_document_evidence id="{evidence_id}" doc="{doc_id}">\n'
        f"{sanitized}\n"
        f"</untrusted_document_evidence>"
    )


def check_access_scope(doc_scope: str, user_scopes: list[str]) -> bool:
    """Verify whether the caller's scopes permit reading a document."""
    if not doc_scope or doc_scope == "public":
        return True
    return doc_scope in user_scopes or "admin" in user_scopes


async def verify_api_token(authorization: str | None = Header(default=None)) -> None:
    """Optional Bearer token verification when ENABLE_AUTH=true."""
    settings = get_settings()
    if not settings.enable_auth:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Bearer token.",
        )
    token = authorization.removeprefix("Bearer ").strip()
    if token != settings.api_auth_token:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid API token.",
        )
