import re
from app.core.text_utils import normalize_text
from app.evidence.repository import EvidenceRepository
from app.models.schemas import (
    CaseAnalysis,
    DefeasibilityObligation,
    EvidenceItem,
    EvidenceType,
)
from app.retrieval.hybrid_retriever import HybridRetriever

COUNTER_CUES = re.compile(
    r"\b(however|contrary|notwithstanding|revoked|repealed|superseded|suspended|prohibited|ineligible|denied)\b|"
    r"(با این حال|برخلاف|لغو|منسوخ|معلق|ممنوع|واجد شرایط نیست|محروم)",
    re.I,
)


class CounterexampleAgent:
    """Agent 6: Actively searches the corpus for grounded counterevidence or contradictions."""

    def __init__(self, retriever: HybridRetriever):
        self.retriever = retriever

    async def run(
        self,
        obligation: DefeasibilityObligation,
        case_analysis: CaseAnalysis,
        executed_queries: set[str],
        access_scopes: list[str] | None = None,
    ) -> tuple[list[EvidenceItem], list[str], bool, str]:
        queries = self._build_counter_queries(obligation, case_analysis)
        fresh = [q for q in queries if q not in executed_queries]
        if not fresh:
            return [], [], False, "Counterexample queries already executed."

        collected: list[EvidenceItem] = []
        found_counter = False

        for q in fresh[:2]:
            hits = self.retriever.search(
                query=q,
                top_k=6,
                access_scopes=access_scopes,
                mode="hybrid_rerank",
            )
            for h in hits:
                norm = normalize_text(h.chunk.text)
                if COUNTER_CUES.search(norm):
                    found_counter = True
                    collected.append(
                        EvidenceRepository.to_evidence_item(
                            h,
                            evidence_type=EvidenceType.COUNTEREVIDENCE,
                            related_rule_ids=[obligation.target_rule_id],
                            obligation_ids=[obligation.obligation_id],
                        )
                    )

        msg = (
            f"Found {len(collected)} grounded counterevidence item(s)."
            if found_counter
            else "No grounded counterevidence found in corpus."
        )
        return collected, fresh[:2], found_counter, msg

    def _build_counter_queries(
        self, obligation: DefeasibilityObligation, case_analysis: CaseAnalysis
    ) -> list[str]:
        entities = " ".join(case_analysis.entities[:3])
        emp = case_analysis.conditions.get("employment_type", "")
        if case_analysis.language == "fa":
            return [
                f"لغو اصلاحیه برخلاف ممنوع {emp} {entities}".strip(),
                f"واجد شرایط نیست مستثنی {entities}".strip(),
            ]
        return [
            f"amendment supersedes repeals ineligible prohibited {emp} {entities}".strip(),
            f"notwithstanding contrary restriction {entities}".strip(),
        ]
