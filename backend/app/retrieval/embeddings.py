import hashlib
import math
import httpx
import numpy as np

from app.core.config import Settings, get_settings
from app.core.text_utils import normalize_text, tokenize_bilingual


class EmbeddingProvider:
    """Configurable multilingual embedding provider (BGE-M3, API, or deterministic local)."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self._st_model = None

    @property
    def dim(self) -> int:
        return self.settings.embedding_dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        provider = self.settings.embedding_provider
        if provider == "sentence_transformers":
            return self._embed_sentence_transformers(texts)
        if provider in ("openai_compatible", "ollama"):
            return self._embed_api(texts)
        return [self._embed_local_hash(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]

    def _embed_sentence_transformers(self, texts: list[str]) -> list[list[float]]:
        if self._st_model is None:
            from sentence_transformers import SentenceTransformer

            self._st_model = SentenceTransformer(self.settings.embedding_model)
        vecs = self._st_model.encode(texts, normalize_embeddings=True)
        return [v.tolist() for v in vecs]

    def _embed_api(self, texts: list[str]) -> list[list[float]]:
        url = f"{self.settings.embedding_base_url.rstrip('/')}/embeddings"
        headers = {"Content-Type": "application/json"}
        if self.settings.embedding_api_key:
            headers["Authorization"] = f"Bearer {self.settings.embedding_api_key}"
        resp = httpx.post(
            url,
            headers=headers,
            json={"model": self.settings.embedding_model, "input": texts},
            timeout=30.0,
        )
        resp.raise_for_status()
        data = resp.json()["data"]
        return [item["embedding"] for item in data]

    def _embed_local_hash(self, text: str) -> list[float]:
        """Deterministic bilingual word + char-trigram feature hashing embedding."""
        dim = self.settings.embedding_dim
        vec = np.zeros(dim, dtype=np.float32)
        norm_text = normalize_text(text).lower()
        tokens = tokenize_bilingual(norm_text, remove_stopwords=True)
        features = list(tokens)
        # Add character 3-grams for morphological / Persian suffix robustness
        padded = f" {norm_text} "
        for i in range(max(0, len(padded) - 2)):
            features.append(f"c3:{padded[i:i+3]}")

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            weight = 1.5 if not feat.startswith("c3:") else 0.4
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        else:
            vec[0] = 1.0 / math.sqrt(1.0)
        return vec.tolist()
