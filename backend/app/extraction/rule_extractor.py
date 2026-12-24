import re
import uuid
from app.core.text_utils import detect_language, normalize_text
from app.models.schemas import (
    DocumentChunk,
    ExtractedRule,
    RuleCondition,
    RuleException,
)

# Bilingual rule, condition, and exception cues (English & Persian)
EXCEPTION_CUES = re.compile(
    r"\b(except|unless|excluding|save for|notwithstanding|provided that|does not apply to|exempt|prohibited for|only if)\b|"
    r"(مگر این\s?که|به استثنای|مستثنی|شامل نمی‌شود|شامل نمی شود|به جز|تبصره|ممنوع است|مشروط به این\s?که)",
    re.I,
)
AMENDMENT_CUES = re.compile(
    r"\b(amends|amendment|supersedes|replaces|repeals|revokes|effective from|effective as of)\b|"
    r"(اصلاحیه|جایگزین می‌شود|جایگزین می شود|لغو می‌گردد|لغو می گردد|ناسخ|لازم‌الاجرا از|معتبر از)",
    re.I,
)
CONDITION_NUMERIC_RE = re.compile(
    r"(?:at least|minimum of|more than|less than|under|over|حداقل|حداکثر|بیش از|کمتر از)\s+(\d+|[۰-۹]+)\s+(years?|months?|days?|سال|ماه|روز)",
    re.I,
)
OBLIGATION_CUES = re.compile(
    r"\b(eligible|must|shall|required to|entitled to|permitted|prohibited|may not|cannot)\b|"
    r"(واجد شرایط|باید|الزامی|مجاز|ممنوع|مشمول|نمی‌تواند|حق دارد)",
    re.I,
)


def extract_rules_from_chunks(
    chunks: list[DocumentChunk],
    low_confidence_threshold: float = 0.72,
) -> list[ExtractedRule]:
    """Extract structured rules from document chunks without inventing missing attributes."""
    rules: list[ExtractedRule] = []
    for chunk in chunks:
        sentences = _split_sentences(chunk.text)
        for sent in sentences:
            if len(sent.strip()) < 18:
                continue
            has_rule_cue = bool(OBLIGATION_CUES.search(sent))
            has_exc_cue = bool(EXCEPTION_CUES.search(sent))
            has_amd_cue = bool(AMENDMENT_CUES.search(sent))

            if not (has_rule_cue or has_exc_cue or has_amd_cue):
                continue

            rule_type = "general_rule"
            if has_amd_cue:
                rule_type = "amendment"
            elif has_exc_cue and not has_rule_cue:
                rule_type = "exception"
            elif "prohibit" in sent.lower() or "may not" in sent.lower() or "ممنوع" in sent:
                rule_type = "prohibition"
            elif "eligib" in sent.lower() or "واجد شرایط" in sent:
                rule_type = "eligibility"

            conditions = _extract_conditions(sent)
            exceptions = _extract_exceptions(sent) if has_exc_cue else []

            confidence = 0.70
            if has_rule_cue:
                confidence += 0.10
            if conditions or exceptions:
                confidence += 0.10
            if chunk.source_span.article or chunk.source_span.section:
                confidence += 0.05
            confidence = min(0.98, round(confidence, 2))

            rule_id = f"R_{chunk.document_id}_{len(rules) + 1:03d}_{uuid.uuid4().hex[:4]}"
            rules.append(
                ExtractedRule(
                    rule_id=rule_id,
                    rule_text=sent.strip(),
                    rule_type=rule_type,
                    conditions=conditions,
                    exceptions=exceptions,
                    scope={
                        k: v
                        for k, v in {
                            "organizational_scope": chunk.metadata.organizational_scope,
                            "language": detect_language(sent),
                        }.items()
                        if v is not None
                    },
                    effective_from=chunk.metadata.effective_from,
                    effective_to=chunk.metadata.effective_to,
                    authority=chunk.metadata.authority,
                    source_document_id=chunk.document_id,
                    source_span=chunk.source_span,
                    extraction_confidence=confidence,
                    human_review_required=confidence < low_confidence_threshold,
                    explicit_facts=[sent.strip()],
                    inferred_facts=[],
                    provenance="deterministic_bilingual_rule_extractor_v1",
                )
            )
    return rules


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!؟؛])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]


def _extract_conditions(sentence: str) -> list[RuleCondition]:
    norm = normalize_text(sentence)
    conditions: list[RuleCondition] = []
    for match in CONDITION_NUMERIC_RE.finditer(norm):
        raw_num = match.group(1)
        unit = match.group(2).lower()
        val = int(raw_num) if raw_num.isdigit() else raw_num
        phrase = match.group(0).lower()
        op = ">=" if any(k in phrase for k in ["at least", "minimum", "more", "حداقل", "بیش"]) else "<="
        field_name = f"duration_{unit}"
        if any(w in norm.lower() for w in ["service", "tenure", "سابقه", "خدمت"]):
            field_name = "service_years" if "year" in unit or "سال" in unit else f"service_{unit}"
        conditions.append(
            RuleCondition(field=field_name, operator=op, value=val, explicit=True)
        )
    return conditions


def _extract_exceptions(sentence: str) -> list[RuleException]:
    m = EXCEPTION_CUES.search(sentence)
    if not m:
        return []
    tail = sentence[m.start() :].strip()
    return [RuleException(condition=tail[:180], description=tail, explicit=True)]
