from abc import ABC, abstractmethod
from app.models.schemas import DefeasibilityObligation


class PriorityStrategy(ABC):
    """Extensible interface for scoring and ranking unresolved defeasibility obligations."""

    @abstractmethod
    def score(self, obligation: DefeasibilityObligation) -> float:
        """Compute priority score for an obligation."""


class RiskAwarePriorityStrategy(PriorityStrategy):
    """Heuristic risk-aware prioritization: (Risk * ExpectedInformationGain) / RetrievalCost.

    Note: Heuristic estimates are normalized in [0, 1] and are not calibrated probabilities.
    """

    def score(self, obligation: DefeasibilityObligation) -> float:
        cost = max(0.1, obligation.retrieval_cost)
        # Penalize repeated searches on the same obligation to encourage breadth
        diminishing_factor = 1.0 / (1.0 + 0.5 * len(obligation.search_queries))
        eig = obligation.expected_information_gain * diminishing_factor
        priority = (obligation.risk * eig) / cost
        return round(priority, 4)


class FIFOPriorityStrategy(PriorityStrategy):
    """Ablation baseline strategy: ignores risk/gain/cost and processes in order."""

    def score(self, obligation: DefeasibilityObligation) -> float:
        return 1.0
