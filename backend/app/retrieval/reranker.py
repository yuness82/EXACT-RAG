from app.core.config import Settings, get_settings
from app.core.text_utils import normalize_text, tokenize_bilingual


class Reranker:
    """Configurable cross-encoder or heuristic overlap reranker."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self._cross_encoder = None

    def rerank(
        self, query: str, candidates: list[tuple[str, str, float]]
    ) -> list[tuple[str, float]]:
        """Rerank (id, text, base_score) -> sorted [(id, rerank_score)]."""
        if not candidates:
            return []
        provider = self.settings.reranker_provider
        if provider == "none":
            return [(cid, base) for cid, _, base in candidates]
        if provider == "cross_encoder":
            return self._rerank_cross_encoder(query, candidates)
        return self._rerank_heuristic(query, candidates)

    def _rerank_cross_encoder(
        self, query: str, candidates: list[tuple[str, str, float]]
    ) -> list[tuple[str, float]]:
        if self._cross_encoder is None:
            from sentence_transformers import CrossEncoder

            self._cross_encoder = CrossEncoder(self.settings.reranker_model)
        pairs = [(query, text) for _, text, _ in candidates]
        scores = self._cross_encoder.predict(pairs)
        ranked = [
            (cid, float(score))
            for (cid, _, _), score in zip(candidates, scores, strict=True)
        ]
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked

    def _rerank_heuristic(
        self, query: str, candidates: list[tuple[str, str, float]]
    ) -> list[tuple[str, float]]:
        q_tokens = set(tokenize_bilingual(query, remove_stopwords=True))
        q_norm = normalize_text(query).lower()
        ranked: list[tuple[str, float]] = []
        for cid, text, base_score in candidates:
            d_tokens = set(tokenize_bilingual(text, remove_stopwords=True))
            overlap = (
                len(q_tokens & d_tokens) / max(1, len(q_tokens))
                if q_tokens
                else 0.0
            )
            exact_bonus = 0.15 if q_norm and q_norm in normalize_text(text).lower() else 0.0
            score = 0.55 * overlap + 0.30 * min(1.0, base_score) + exact_bonus
            ranked.append((cid, round(float(score), 4)))
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked
