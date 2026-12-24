from datetime import date
from app.models.schemas import (
    ApplicabilityDecision,
    ApplicabilityStatus,
    CaseAnalysis,
    EvidenceItem,
    ExtractedRule,
)


class ApplicabilityVerifierAgent:
    """Agent 5: Verifies whether a rule applies to the user's case facts & dates."""

    async def run(
        self,
        rule: ExtractedRule,
        case_analysis: CaseAnalysis,
        evidence: list[EvidenceItem],
    ) -> ApplicabilityDecision:
        matched: list[str] = []
        violated: list[str] = []
        missing: list[str] = []

        facts = case_analysis.conditions

        # 1. Check numeric / explicit rule conditions
        for cond in rule.conditions:
            if cond.field not in facts:
                missing.append(f"{cond.field} ({cond.operator} {cond.value})")
                continue
            val = facts[cond.field]
            if isinstance(val, (int, float)) and isinstance(cond.value, (int, float)):
                ok = _eval_op(val, cond.operator, cond.value)
                desc = f"{cond.field}={val} {cond.operator} {cond.value}"
                (matched if ok else violated).append(desc)
            else:
                if str(val).lower() == str(cond.value).lower():
                    matched.append(f"{cond.field}={val}")
                else:
                    violated.append(f"{cond.field}={val} != {cond.value}")

        # 2. Check explicit rule exceptions against case facts
        emp_type = str(facts.get("employment_type", "")).lower()
        for exc in rule.exceptions:
            exc_lower = exc.condition.lower()
            if emp_type and emp_type in exc_lower:
                violated.append(f"Excluded by exception: {exc.condition[:100]}")

        # 3. Check temporal validity if reference_date is provided
        ref_date = case_analysis.temporal_constraints.get("reference_date") or str(
            date.today()
        )
        if rule.effective_from and ref_date < rule.effective_from:
            violated.append(
                f"Not yet effective (effective_from={rule.effective_from}, ref={ref_date})"
            )
        if rule.effective_to and ref_date > rule.effective_to:
            violated.append(
                f"Expired (effective_to={rule.effective_to}, ref={ref_date})"
            )

        # 4. Check organizational scope if specified
        rule_org = rule.scope.get("organizational_scope")
        case_org = facts.get("organizational_scope")
        if rule_org and case_org and str(rule_org).lower() != str(case_org).lower():
            violated.append(
                f"Organizational scope mismatch (rule={rule_org}, case={case_org})"
            )

        ev_ids = [
            e.evidence_id for e in evidence if rule.rule_id in e.related_rule_ids
        ]

        if violated:
            status = ApplicabilityStatus.NOT_APPLICABLE
            explanation = f"Rule is NOT applicable: {'; '.join(violated)}."
        elif missing:
            status = (
                ApplicabilityStatus.PARTIALLY_APPLICABLE
                if matched
                else ApplicabilityStatus.UNKNOWN
            )
            explanation = (
                f"Missing required case facts: {', '.join(missing)}. "
                "Cannot assume missing conditions are satisfied."
            )
        elif matched:
            status = ApplicabilityStatus.APPLICABLE
            explanation = f"All checked conditions matched: {', '.join(matched)}."
        else:
            status = ApplicabilityStatus.PARTIALLY_APPLICABLE
            explanation = "No explicit condition violations found; scope verification partial."

        return ApplicabilityDecision(
            rule_id=rule.rule_id,
            status=status,
            matched_conditions=matched,
            violated_conditions=violated,
            missing_conditions=missing,
            evidence_ids=ev_ids,
            explanation=explanation,
        )


def _eval_op(lhs: float, op: str, rhs: float) -> bool:
    if op == ">=":
        return lhs >= rhs
    if op == "<=":
        return lhs <= rhs
    if op == ">":
        return lhs > rhs
    if op == "<":
        return lhs < rhs
    return lhs == rhs
