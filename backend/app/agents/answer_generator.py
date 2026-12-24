from app.core.llm import LLMClient
from app.core.security import wrap_untrusted_evidence
from app.models.schemas import (
    AnswerStatus,
    ApplicabilityDecision,
    ApplicabilityStatus,
    CaseAnalysis,
    Citation,
    DefeasibilityObligation,
    EvidenceItem,
    EvidenceType,
    FinalAnswer,
    ObligationStatus,
    PrecedenceDecision,
)


class GroundedAnswerGenerator:
    """Agent 8: Synthesizes the final answer strictly from verified evidence & obligation states."""

    SYSTEM_PROMPT = (
        "You are the Grounded Answer Generator in EXACT-RAG. "
        "Synthesize a concise, accurate answer in the user's language (English or Persian) "
        "strictly from the verified evidence. Never fabricate citations or ignore exceptions."
    )

    def __init__(self, llm: LLMClient | None = None):
        self.llm = llm or LLMClient()

    async def run(
        self,
        query: str,
        case_analysis: CaseAnalysis,
        evidence: list[EvidenceItem],
        obligations: list[DefeasibilityObligation],
        applicability_decisions: list[ApplicabilityDecision],
        precedence_decisions: list[PrecedenceDecision],
        budget_exhausted: bool = False,
    ) -> tuple[FinalAnswer, int]:
        status = self._determine_status(
            evidence, obligations, applicability_decisions, precedence_decisions, budget_exhausted
        )

        citations = [
            Citation(
                evidence_id=e.evidence_id,
                document_id=e.document_id,
                document_title=e.document_title,
                page=e.source_span.page,
                section=e.source_span.section,
                article=e.source_span.article,
                start_offset=e.source_span.start_offset,
                end_offset=e.source_span.end_offset,
                excerpt=e.text[:220],
            )
            for e in evidence[:6]
        ]

        exceptions = [
            e.text[:200]
            for e in evidence
            if e.evidence_type in (EvidenceType.EXCEPTION, EvidenceType.RESTRICTION)
        ]
        conflicts = [
            e.text[:200]
            for e in evidence
            if e.evidence_type == EvidenceType.COUNTEREVIDENCE
        ]
        conditions = []
        for dec in applicability_decisions:
            if dec.missing_conditions:
                conditions.extend(
                    [f"Missing condition: {m}" for m in dec.missing_conditions]
                )
            if dec.violated_conditions:
                conditions.extend(dec.violated_conditions)

        uncertainties = [
            f"{o.obligation_id} ({o.obligation_type.value}): {o.status.value} - {o.resolution_reason or o.search_intent}"
            for o in obligations
            if o.status in (ObligationStatus.UNRESOLVED, ObligationStatus.INCONCLUSIVE)
        ]
        if budget_exhausted and uncertainties:
            uncertainties.insert(
                0, "Investigation stopped due to resource budget before all critical obligations resolved."
            )

        tokens_used = 0
        direct_answer = ""
        if self.llm.settings.llm_provider != "mock" and evidence:
            ev_block = "\n".join(
                wrap_untrusted_evidence(e.evidence_id, e.document_id, e.text[:400])
                for e in evidence[:6]
            )
            prompt = (
                f"Query ({case_analysis.language}): {query}\n"
                f"Verification Status: {status.value}\n"
                f"Exceptions found: {exceptions}\n"
                f"Conflicts: {conflicts}\n"
                f"Conditions/Violations: {conditions}\n"
                f"Evidence:\n{ev_block}\n"
                "Write a clear, grounded answer citing document IDs."
            )
            try:
                resp = await self.llm.complete(self.SYSTEM_PROMPT, prompt)
                direct_answer = resp.content.strip()
                tokens_used = resp.tokens_used
            except Exception:  # noqa: BLE001
                direct_answer = ""

        if not direct_answer:
            direct_answer = self._deterministic_answer(
                case_analysis.language, status, evidence, exceptions, conditions, conflicts
            )

        return (
            FinalAnswer(
                direct_answer=direct_answer,
                verification_status=status,
                supporting_evidence=[
                    c
                    for c, e in zip(citations, evidence[:6], strict=False)
                    if e.evidence_type == EvidenceType.SUPPORTING_RULE
                ],
                relevant_exceptions=exceptions,
                conditions_and_limitations=conditions,
                conflicting_evidence=conflicts,
                unresolved_uncertainties=uncertainties,
                citations=citations,
                confidence_note=(
                    "Budget exhausted before full defeasibility verification."
                    if budget_exhausted
                    else f"Status determined via {len(obligations)} defeasibility obligation(s)."
                ),
            ),
            tokens_used,
        )

    def _determine_status(
        self,
        evidence: list[EvidenceItem],
        obligations: list[DefeasibilityObligation],
        applicability: list[ApplicabilityDecision],
        precedence: list[PrecedenceDecision],
        budget_exhausted: bool,
    ) -> AnswerStatus:
        if not evidence:
            return AnswerStatus.INSUFFICIENT_EVIDENCE

        unresolved_conflict = any(not p.resolved for p in precedence)
        if unresolved_conflict:
            return AnswerStatus.CONFLICTING_EVIDENCE

        defeated = any(o.status == ObligationStatus.DEFEATED for o in obligations)
        not_applicable = any(
            a.status == ApplicabilityStatus.NOT_APPLICABLE for a in applicability
        )
        if defeated or not_applicable:
            return AnswerStatus.DEFEATED

        if budget_exhausted and any(
            o.status == ObligationStatus.UNRESOLVED and o.risk >= 0.65
            for o in obligations
        ):
            return AnswerStatus.INSUFFICIENT_EVIDENCE

        has_missing = any(
            a.status in (ApplicabilityStatus.PARTIALLY_APPLICABLE, ApplicabilityStatus.UNKNOWN)
            for a in applicability
        )
        has_restrictions = any(
            e.evidence_type == EvidenceType.RESTRICTION for e in evidence
        )
        if has_missing or has_restrictions:
            return AnswerStatus.SUPPORTED_WITH_CONDITIONS

        return AnswerStatus.SUPPORTED

    def _deterministic_answer(
        self,
        lang: str,
        status: AnswerStatus,
        evidence: list[EvidenceItem],
        exceptions: list[str],
        conditions: list[str],
        conflicts: list[str],
    ) -> str:
        is_fa = lang == "fa"
        if status == AnswerStatus.INSUFFICIENT_EVIDENCE:
            return (
                "شواهد کافی و قطعی در اسناد بارگذاری‌شده برای پاسخ‌گویی به این پرسش یافت نشد."
                if is_fa
                else "Insufficient verified evidence in the corpus to answer this query conclusively."
            )
        if status == AnswerStatus.DEFEATED:
            reason = (exceptions + conditions + conflicts)[0] if (exceptions or conditions or conflicts) else ""
            return (
                f"بر اساس شواهد و استثنائات یافت‌شده، نتیجه‌گیری اولیه نقض (Defeated) شد: {reason}"
                if is_fa
                else f"The candidate rule is DEFEATED for this case based on retrieved evidence: {reason}"
            )
        if status == AnswerStatus.CONFLICTING_EVIDENCE:
            return (
                "شواهد متعارض در اسناد یافت شد و اطلاعات کافی برای تعیین اولویت قطعی وجود ندارد."
                if is_fa
                else "Conflicting rules were found in the corpus without sufficient provenance to resolve precedence."
            )
        if status == AnswerStatus.SUPPORTED_WITH_CONDITIONS:
            cond_str = "; ".join(conditions[:2]) if conditions else "applicable scope limits"
            return (
                f"پاسخ مشروط به رعایت موارد زیر تایید می‌شود: {cond_str}"
                if is_fa
                else f"Supported with conditions/limitations: {cond_str}"
            )
        top_ev = evidence[0].text[:220] if evidence else ""
        return (
            f"بر اساس اسناد بازیابی‌شده تایید می‌شود: {top_ev}"
            if is_fa
            else f"Supported by verified corpus evidence: {top_ev}"
        )
