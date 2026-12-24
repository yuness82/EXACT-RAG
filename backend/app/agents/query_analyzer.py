import re
from typing import Any

from app.core.llm import LLMClient
from app.core.text_utils import detect_language, normalize_text, tokenize_bilingual
from app.models.schemas import CaseAnalysis


class QueryAnalyzerAgent:
    """Agent 1: Extracts entities, conditions, temporal constraints, and missing info."""

    SYSTEM_PROMPT = (
        "You are the Query and Case Analyzer Agent in EXACT-RAG. "
        "Extract query_type, entities, conditions, temporal_constraints, missing_information, "
        "and required_evidence_types. Never assume missing conditions are satisfied."
    )

    def __init__(self, llm: LLMClient | None = None):
        self.llm = llm or LLMClient()

    async def run(
        self,
        query: str,
        language: str = "auto",
        case_facts: dict[str, Any] | None = None,
    ) -> tuple[CaseAnalysis, int]:
        lang = detect_language(query) if language == "auto" else language
        facts = dict(case_facts or {})

        if self.llm.settings.llm_provider != "mock":
            prompt = (
                f"Query ({lang}): {query}\n"
                f"Explicit user case facts: {facts}\n"
                "Return JSON matching CaseAnalysis schema."
            )
            parsed, tokens, _ = await self.llm.complete_structured(
                self.SYSTEM_PROMPT, prompt, CaseAnalysis
            )
            if parsed is not None:
                parsed.language = lang
                parsed.conditions = {**parsed.conditions, **facts}
                return parsed, tokens

        # Deterministic bilingual extraction (works offline and as structured baseline)
        norm = normalize_text(query)
        lower = norm.lower()
        conditions: dict[str, Any] = dict(facts)
        temporal: dict[str, Any] = {}
        missing: list[str] = []

        # Extract numeric service/tenure years
        yr_match = re.search(r"(\d+)\s*(?:years?|سال)", lower)
        if yr_match and "service_years" not in conditions:
            conditions["service_years"] = int(yr_match.group(1))

        # Employment / contract type cues
        if any(w in lower for w in ["contractual", "contractor", "قراردادی", "پیمانی"]):
            conditions.setdefault("employment_type", "contractual")
        elif any(w in lower for w in ["permanent", "full-time", "رسمی", "دائمی"]):
            conditions.setdefault("employment_type", "permanent")
        elif any(w in lower for w in ["probation", "آزمایشی"]):
            conditions.setdefault("employment_type", "probationary")

        # Date cues
        date_match = re.search(r"\b(20\d{2}-\d{2}-\d{2}|14\d{2}/\d{2}/\d{2})\b", norm)
        if date_match:
            temporal["reference_date"] = date_match.group(1)

        query_type = "general"
        if any(w in lower for w in ["eligible", "qualify", "entitled", "واجد شرایط", "مشمول"]):
            query_type = "eligibility"
        elif any(w in lower for w in ["allowed", "permitted", "prohibited", "مجاز", "ممنوع"]):
            query_type = "permission"
        elif any(w in lower for w in ["amend", "supersede", "valid", "اصلاحیه", "معتبر", "لغو"]):
            query_type = "validity"

        if "employment_type" not in conditions and query_type == "eligibility":
            missing.append("employment_type")

        entities = tokenize_bilingual(norm, remove_stopwords=True)[:8]
        analysis = CaseAnalysis(
            query_type=query_type,
            language=lang,
            entities=entities,
            conditions=conditions,
            temporal_constraints=temporal,
            missing_information=missing,
            required_evidence_types=[
                "primary_rule",
                "exceptions",
                "applicability_conditions",
                "amendments",
            ],
        )
        return analysis, 0
