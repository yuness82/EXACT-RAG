from dataclasses import dataclass
from app.models.schemas import DefeasibilityObligation, ObligationStatus, PrecedenceDecision


@dataclass
class StoppingDecision:
    should_stop: bool
    reason: str
    budget_exhausted: bool = False


class StoppingPolicy:
    """Evaluates whether the Defeasibility-Obligation Controller should halt."""

    def __init__(
        self,
        max_iterations: int = 6,
        max_retrieval_calls: int = 18,
        max_tokens: int = 24000,
        timeout_seconds: float = 90.0,
        critical_risk_threshold: float = 0.65,
        remaining_risk_threshold: float = 0.35,
    ):
        self.max_iterations = max_iterations
        self.max_retrieval_calls = max_retrieval_calls
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self.critical_risk_threshold = critical_risk_threshold
        self.remaining_risk_threshold = remaining_risk_threshold

    def evaluate(
        self,
        obligations: list[DefeasibilityObligation],
        precedence_decisions: list[PrecedenceDecision],
        iterations: int,
        retrieval_calls: int,
        tokens_used: int,
        elapsed_seconds: float,
        consecutive_empty_rounds: int,
    ) -> StoppingDecision:
        if iterations >= self.max_iterations:
            return StoppingDecision(True, "Maximum controller iterations reached.", budget_exhausted=True)
        if retrieval_calls >= self.max_retrieval_calls:
            return StoppingDecision(True, "Maximum retrieval call budget exhausted.", budget_exhausted=True)
        if tokens_used >= self.max_tokens:
            return StoppingDecision(True, "Token budget exhausted.", budget_exhausted=True)
        if elapsed_seconds >= self.timeout_seconds:
            return StoppingDecision(True, "Wall-clock timeout reached.", budget_exhausted=True)

        if any(not p.resolved for p in precedence_decisions):
            return StoppingDecision(True, "Irreconcilable precedence conflict detected.")

        unresolved = [
            o for o in obligations if o.status == ObligationStatus.UNRESOLVED
        ]
        if not unresolved:
            return StoppingDecision(True, "All defeasibility obligations resolved.")

        if consecutive_empty_rounds >= 3:
            return StoppingDecision(True, "No additional useful evidence found across consecutive rounds.")

        total_risk = sum(o.risk for o in unresolved)
        has_critical = any(o.risk >= self.critical_risk_threshold for o in unresolved)
        if not has_critical and total_risk < self.remaining_risk_threshold:
            return StoppingDecision(
                True,
                f"Remaining unresolved risk ({total_risk:.2f}) below threshold ({self.remaining_risk_threshold:.2f}).",
            )

        return StoppingDecision(False, "Continue resolving high-priority obligations.")
