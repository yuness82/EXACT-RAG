from app.controller.priority_strategy import (
    PriorityStrategy,
    RiskAwarePriorityStrategy,
)
from app.models.schemas import (
    DefeasibilityObligation,
    ObligationStatus,
    ObligationTransition,
)


class ObligationController:
    """Manages obligation lifecycle, priority ranking, and state transitions."""

    def __init__(self, priority_strategy: PriorityStrategy | None = None):
        self.priority_strategy = priority_strategy or RiskAwarePriorityStrategy()

    def rank_unresolved(
        self, obligations: list[DefeasibilityObligation]
    ) -> list[DefeasibilityObligation]:
        unresolved = [
            o for o in obligations if o.status == ObligationStatus.UNRESOLVED
        ]
        for o in unresolved:
            o.priority_score = self.priority_strategy.score(o)
        unresolved.sort(key=lambda x: x.priority_score, reverse=True)
        return unresolved

    def select_next(
        self, obligations: list[DefeasibilityObligation]
    ) -> DefeasibilityObligation | None:
        ranked = self.rank_unresolved(obligations)
        if not ranked:
            return None
        chosen = ranked[0]
        self.transition(
            chosen,
            ObligationStatus.SEARCHING,
            f"Selected for investigation (priority={chosen.priority_score}).",
        )
        return chosen

    @staticmethod
    def transition(
        obligation: DefeasibilityObligation,
        new_status: ObligationStatus,
        reason: str,
        evidence_ids: list[str] | None = None,
        queries: list[str] | None = None,
    ) -> None:
        old_status = obligation.status
        obligation.status = new_status
        obligation.resolution_reason = reason
        if evidence_ids:
            existing = set(obligation.evidence_ids)
            obligation.evidence_ids.extend(
                [eid for eid in evidence_ids if eid not in existing]
            )
        if queries:
            obligation.search_queries.extend(queries)
        obligation.history.append(
            ObligationTransition(
                from_status=old_status,
                to_status=new_status,
                reason=reason,
            )
        )
