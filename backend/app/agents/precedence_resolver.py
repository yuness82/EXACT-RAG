import re
from app.extraction.rule_extractor import AMENDMENT_CUES
from app.models.schemas import EvidenceItem, ExtractedRule, PrecedenceDecision


class PrecedenceResolverAgent:
    """Agent 7: Resolves conflicts between rules using explicit provenance & configurable policy."""

    def __init__(self, policy: str = "explicit_supersession_then_specificity_then_date"):
        self.policy = policy

    async def run(
        self,
        rule_a: ExtractedRule,
        rule_b: ExtractedRule,
        evidence: list[EvidenceItem],
    ) -> PrecedenceDecision:
        ev_ids = [
            e.evidence_id
            for e in evidence
            if rule_a.rule_id in e.related_rule_ids
            or rule_b.rule_id in e.related_rule_ids
        ]

        # 1. Explicit supersession / repeal statement
        a_supersedes = bool(AMENDMENT_CUES.search(rule_a.rule_text))
        b_supersedes = bool(AMENDMENT_CUES.search(rule_b.rule_text))
        if b_supersedes and not a_supersedes:
            return PrecedenceDecision(
                rule_a_id=rule_a.rule_id,
                rule_b_id=rule_b.rule_id,
                winner_rule_id=rule_b.rule_id,
                resolved=True,
                policy_used=self.policy,
                reason="Rule B contains explicit amendment/supersession language.",
                evidence_ids=ev_ids,
            )
        if a_supersedes and not b_supersedes:
            return PrecedenceDecision(
                rule_a_id=rule_a.rule_id,
                rule_b_id=rule_b.rule_id,
                winner_rule_id=rule_a.rule_id,
                resolved=True,
                policy_used=self.policy,
                reason="Rule A contains explicit amendment/supersession language.",
                evidence_ids=ev_ids,
            )

        # 2. Specificity: explicit exception or narrower scope
        a_spec = len(rule_a.exceptions) + len(rule_a.conditions)
        b_spec = len(rule_b.exceptions) + len(rule_b.conditions)
        if rule_b.rule_type in ("exception", "amendment") and rule_a.rule_type != rule_b.rule_type:
            return PrecedenceDecision(
                rule_a_id=rule_a.rule_id,
                rule_b_id=rule_b.rule_id,
                winner_rule_id=rule_b.rule_id,
                resolved=True,
                policy_used=self.policy,
                reason=f"Rule B ({rule_b.rule_type}) is more specific than Rule A ({rule_a.rule_type}).",
                evidence_ids=ev_ids,
            )

        # 3. Effective date comparison (only when both dates are explicitly present)
        if rule_a.effective_from and rule_b.effective_from:
            if rule_b.effective_from > rule_a.effective_from:
                return PrecedenceDecision(
                    rule_a_id=rule_a.rule_id,
                    rule_b_id=rule_b.rule_id,
                    winner_rule_id=rule_b.rule_id,
                    resolved=True,
                    policy_used=self.policy,
                    reason=f"Rule B has newer effective_from ({rule_b.effective_from} > {rule_a.effective_from}).",
                    evidence_ids=ev_ids,
                )
            if rule_a.effective_from > rule_b.effective_from:
                return PrecedenceDecision(
                    rule_a_id=rule_a.rule_id,
                    rule_b_id=rule_b.rule_id,
                    winner_rule_id=rule_a.rule_id,
                    resolved=True,
                    policy_used=self.policy,
                    reason=f"Rule A has newer effective_from ({rule_a.effective_from} > {rule_b.effective_from}).",
                    evidence_ids=ev_ids,
                )

        if abs(a_spec - b_spec) >= 2:
            winner = rule_a.rule_id if a_spec > b_spec else rule_b.rule_id
            return PrecedenceDecision(
                rule_a_id=rule_a.rule_id,
                rule_b_id=rule_b.rule_id,
                winner_rule_id=winner,
                resolved=True,
                policy_used=self.policy,
                reason="Resolved by rule condition/exception specificity.",
                evidence_ids=ev_ids,
            )

        # Insufficient provenance to resolve conflict
        return PrecedenceDecision(
            rule_a_id=rule_a.rule_id,
            rule_b_id=rule_b.rule_id,
            winner_rule_id=None,
            resolved=False,
            policy_used=self.policy,
            reason="Insufficient explicit date, authority, or supersession metadata to resolve conflict.",
            evidence_ids=ev_ids,
        )
