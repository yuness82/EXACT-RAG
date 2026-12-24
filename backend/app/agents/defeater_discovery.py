import uuid
from pydantic import BaseModel, Field

from app.core.llm import LLMClient
from app.core.security import wrap_untrusted_evidence
from app.models.schemas import (
    CaseAnalysis,
    DefeasibilityObligation,
    ExtractedRule,
    ObligationStatus,
    ObligationTransition,
    ObligationType,
)


class _GeneratedObligationList(BaseModel):
    obligations: list[dict] = Field(default_factory=list)


class DefeaterDiscoveryAgent:
    """Agent 3: Transforms candidate rules into bounded, verifiable defeasibility obligations."""

    SYSTEM_PROMPT = (
        "You are the Defeater Discovery Agent in EXACT-RAG. "
        "For each candidate rule, generate targeted defeasibility obligations that could "
        "invalidate, restrict, qualify, or supersede the rule for the user's case."
    )

    def __init__(self, llm: LLMClient | None = None, max_per_rule: int = 4):
        self.llm = llm or LLMClient()
        self.max_per_rule = max_per_rule

    async def run(
        self,
        query: str,
        case_analysis: CaseAnalysis,
        candidate_rules: list[ExtractedRule],
    ) -> tuple[list[DefeasibilityObligation], int]:
        obligations: list[DefeasibilityObligation] = []
        total_tokens = 0
        is_fa = case_analysis.language == "fa"

        if not candidate_rules:
            return [], 0

        for rule in candidate_rules[:3]:
            rule_obligations: list[DefeasibilityObligation] = []

            if self.llm.settings.llm_provider != "mock":
                wrapped_rule = wrap_untrusted_evidence(
                    rule.rule_id, rule.source_document_id, rule.rule_text
                )
                prompt = (
                    f"Query: {query}\nCase conditions: {case_analysis.conditions}\n"
                    f"Candidate rule:\n{wrapped_rule}\n"
                    f"Generate up to {self.max_per_rule} obligations using types: "
                    f"{[t.value for t in ObligationType]}."
                )
                parsed, tokens, _ = await self.llm.complete_structured(
                    self.SYSTEM_PROMPT, prompt, _GeneratedObligationList
                )
                total_tokens += tokens
                if parsed and parsed.obligations:
                    for item in parsed.obligations[: self.max_per_rule]:
                        try:
                            o_type = ObligationType(item.get("obligation_type", "EXCEPTION_EXISTS"))
                            rule_obligations.append(
                                self._make_obligation(
                                    target_rule_id=rule.rule_id,
                                    o_type=o_type,
                                    intent=str(item.get("search_intent", ""))[:220],
                                    risk=float(item.get("risk", 0.75)),
                                )
                            )
                        except Exception:  # noqa: BLE001
                            continue

            if not rule_obligations:
                rule_obligations = self._deterministic_obligations(
                    rule, case_analysis, is_fa
                )

            obligations.extend(rule_obligations[: self.max_per_rule])

        return obligations, total_tokens

    def _deterministic_obligations(
        self, rule: ExtractedRule, case: CaseAnalysis, is_fa: bool
    ) -> list[DefeasibilityObligation]:
        emp_type = case.conditions.get("employment_type", "")
        obs: list[DefeasibilityObligation] = []

        # 1. Exception obligation
        exc_intent = (
            f"بررسی استثنائات و محدودیت‌های قانون ({emp_type or 'گروه‌های شغلی'})"
            if is_fa
            else f"Check exceptions or exclusions to rule '{rule.rule_text[:80]}' for {emp_type or 'category/group'}"
        )
        obs.append(
            self._make_obligation(
                rule.rule_id,
                ObligationType.EXCEPTION_EXISTS,
                exc_intent,
                risk=0.90,
                eig=0.85,
                cost=0.45,
            )
        )

        # 2. Applicability / prerequisite check
        app_intent = (
            f"بررسی انطباق شرایط و پیش‌نیازهای قانون با پرونده کاربر"
            if is_fa
            else f"Verify rule conditions, prerequisites, and scope against case facts {case.conditions}"
        )
        obs.append(
            self._make_obligation(
                rule.rule_id,
                ObligationType.MISSING_PREREQUISITE
                if case.missing_information
                else ObligationType.APPLICABILITY_RESTRICTED,
                app_intent,
                risk=0.82,
                eig=0.80,
                cost=0.30,
            )
        )

        # 3. Supersession / amendment check
        sup_intent = (
            f"بررسی اصلاحیه، بخشنامه جایگزین یا اعتبار زمانی قانون"
            if is_fa
            else f"Check whether rule from {rule.source_document_id} has been amended, repealed, or superseded"
        )
        obs.append(
            self._make_obligation(
                rule.rule_id,
                ObligationType.SUPERSEDED_RULE,
                sup_intent,
                risk=0.78,
                eig=0.75,
                cost=0.40,
            )
        )

        # 4. Contradictory evidence / counterexample check
        ctr_intent = (
            f"جستجوی شواهد متعارض یا مثال نقض در سایر اسناد"
            if is_fa
            else f"Search for contradictory clauses or counterexamples that defeat '{rule.rule_text[:70]}'"
        )
        obs.append(
            self._make_obligation(
                rule.rule_id,
                ObligationType.CONTRADICTORY_EVIDENCE,
                ctr_intent,
                risk=0.72,
                eig=0.70,
                cost=0.50,
            )
        )
        return obs

    @staticmethod
    def _make_obligation(
        target_rule_id: str,
        o_type: ObligationType,
        intent: str,
        risk: float = 0.75,
        eig: float = 0.75,
        cost: float = 0.45,
    ) -> DefeasibilityObligation:
        oid = f"O_{uuid.uuid4().hex[:6].upper()}"
        return DefeasibilityObligation(
            obligation_id=oid,
            target_rule_id=target_rule_id,
            obligation_type=o_type,
            search_intent=intent,
            risk=min(1.0, max(0.0, risk)),
            expected_information_gain=min(1.0, max(0.0, eig)),
            retrieval_cost=min(1.0, max(0.1, cost)),
            status=ObligationStatus.UNRESOLVED,
            history=[
                ObligationTransition(
                    from_status=None,
                    to_status=ObligationStatus.UNRESOLVED,
                    reason="Generated by Defeater Discovery Agent",
                )
            ],
        )
