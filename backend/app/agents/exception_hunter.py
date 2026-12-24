import re
from app.core.text_utils import normalize_text
from app.evidence.repository import EvidenceRepository
from app.extraction.rule_extractor import EXCEPTION_CUES
from app.models.schemas import (
    CaseAnalysis,
    DefeasibilityObligation,
    EvidenceItem,
    EvidenceType,
)
from app.retrieval.hybrid_retriever import HybridRetriever


class ExceptionHunterAgent:
    """Agent 4: Conducts targeted searches for exceptions, exclusions, and restrictions."""

    def __init__(self, retriever: HybridRetriever):
        self.retriever = retriever

    async def run(
        self,
        obligation: DefeasibilityObligation,
        case_analysis: CaseAnalysis,
        executed_queries: set[str],
        access_scopes: list[str] | None = None,
    ) -> tuple[list[EvidenceItem], list[str], bool, str]:
        queries = self._build_targeted_queries(obligation, case_analysis)
        fresh_queries = [q for q in queries if q not in executed_queries]
        if not fresh_queries:
            return [], [], False, "All targeted exception queries already executed."

        collected: list[EvidenceItem] = []
        found_exception = False
        emp_type = str(case_analysis.conditions.get("employment_type", "")).lower()

        for q in fresh_queries[:2]:
            hits = self.retriever.search(
                query=q,
                top_k=6,
                access_scopes=access_scopes,
                mode="hybrid_rerank",
            )
            for h in hits:
                norm_txt = normalize_text(h.chunk.text).lower()
                has_exc = bool(EXCEPTION_CUES.search(h.chunk.text))
                mentions_case = (
                    not emp_type
                    or emp_type in norm_txt
                    or any(e.lower() in norm_txt for e in case_analysis.entities[:3])
                )
                if has_exc and mentions_case:
                    found_exception = True
                    ev = EvidenceRepository.to_evidence_item(
                        h,
                        evidence_type=EvidenceType.EXCEPTION,
                        related_rule_ids=[obligation.target_rule_id],
                        obligation_ids=[obligation.obligation_id],
                    )
                    collected.append(ev)
                elif has_exc or _has_restriction_cue(norm_txt):
                    ev = EvidenceRepository.to_evidence_item(
                        h,
                        evidence_type=EvidenceType.RESTRICTION,
                        related_rule_ids=[obligation.target_rule_id],
                        obligation_ids=[obligation.obligation_id],
                    )
                    collected.append(ev)

        summary = (
            f"Found {len(collected)} exception/restriction evidence item(s)."
            if found_exception
            else "No explicit defeating exception found in targeted search."
        )
        return collected, fresh_queries[:2], found_exception, summary

    def _build_targeted_queries(
        self, obligation: DefeasibilityObligation, case_analysis: CaseAnalysis
    ) -> list[str]:
        entities = " ".join(case_analysis.entities[:3])
        emp = case_analysis.conditions.get("employment_type", "")
        if case_analysis.language == "fa":
            return [
                f"استثناء تبصره شامل نمی‌شود {emp} {entities}".strip(),
                f"محدودیت شرط عدم شمول {entities} {obligation.search_intent[:40]}".strip(),
            ]
        return [
            f"except unless excluded does not apply {emp} {entities}".strip(),
            f"exception restriction limitation {emp} {entities}".strip(),
        ]


def _has_restriction_cue(text_lower: str) -> bool:
    return bool(
        re.search(
            r"\b(only|limited to|restricted to|subject to|provided that)\b|(فقط|منحصرا|مشروط به|صرفا)",
            text_lower,
        )
    )
