from dataclasses import dataclass
from typing import Any

from app.core.config import Settings, get_settings
from app.models.schemas import DocumentChunk, DocumentMetadata, SourceSpan
from app.retrieval.dense_retriever import DenseRetriever
from app.retrieval.reranker import Reranker
from app.retrieval.sparse_retriever import SparseRetriever


@dataclass
class RetrievedChunk:
    chunk: DocumentChunk
    dense_score: float
    sparse_score: float
    hybrid_score: float
    rerank_score: float
    retrieval_method: str


class HybridRetriever:
    """Combines dense (Qdrant) + sparse (BM25) via RRF and optional reranking."""

    def __init__(
        self,
        dense: DenseRetriever | None = None,
        sparse: SparseRetriever | None = None,
        reranker: Reranker | None = None,
        settings: Settings | None = None,
    ):
        self.settings = settings or get_settings()
        self.dense = dense or DenseRetriever(settings=self.settings)
        self.sparse = sparse or SparseRetriever()
        self.reranker = reranker or Reranker(settings=self.settings)

    def index_chunks(self, chunks: list[DocumentChunk]) -> None:
        self.dense.index_chunks(chunks)
        self.sparse.index_chunks(chunks)

    def delete_document(self, document_id: str) -> None:
        self.dense.delete_document(document_id)
        self.sparse.delete_document(document_id)

    def search(
        self,
        query: str,
        top_k: int | None = None,
        access_scopes: list[str] | None = None,
        metadata_filters: dict[str, Any] | None = None,
        mode: str = "hybrid_rerank",
    ) -> list[RetrievedChunk]:
        k = top_k or self.settings.max_retrieved_chunks
        fetch_k = max(k * 2, 12)

        dense_hits = (
            self.dense.search(
                query,
                top_k=fetch_k,
                access_scopes=access_scopes,
                metadata_filters=metadata_filters,
            )
            if mode != "sparse_only"
            else []
        )
        sparse_hits = (
            self.sparse.search(
                query,
                top_k=fetch_k,
                access_scopes=access_scopes,
                metadata_filters=metadata_filters,
            )
            if mode != "dense_only"
            else []
        )

        rrf_k = 60.0
        chunk_map: dict[str, DocumentChunk] = {}
        dense_scores: dict[str, float] = {}
        sparse_scores: dict[str, float] = {}
        rrf_scores: dict[str, float] = {}

        for rank, (cid, score, payload) in enumerate(dense_hits, start=1):
            dense_scores[cid] = score
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            if cid not in chunk_map:
                chunk_map[cid] = self.sparse.get_chunk(cid) or _payload_to_chunk(
                    cid, payload
                )

        max_bm25 = max((s for _, s, _ in sparse_hits), default=1.0) or 1.0
        for rank, (cid, score, chunk) in enumerate(sparse_hits, start=1):
            sparse_scores[cid] = score / max_bm25
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            chunk_map[cid] = chunk

        if not chunk_map:
            return []

        max_rrf = max(rrf_scores.values()) or 1.0
        candidates = [
            (cid, chunk_map[cid].text, rrf_scores[cid] / max_rrf)
            for cid in chunk_map
        ]

        if mode in ("hybrid_rerank", "rerank"):
            reranked = self.reranker.rerank(query, candidates)
        else:
            reranked = sorted(
                [(cid, base) for cid, _, base in candidates],
                key=lambda x: x[1],
                reverse=True,
            )

        results: list[RetrievedChunk] = []
        for cid, r_score in reranked[:k]:
            results.append(
                RetrievedChunk(
                    chunk=chunk_map[cid],
                    dense_score=round(dense_scores.get(cid, 0.0), 4),
                    sparse_score=round(sparse_scores.get(cid, 0.0), 4),
                    hybrid_score=round(rrf_scores[cid] / max_rrf, 4),
                    rerank_score=round(r_score, 4),
                    retrieval_method=mode,
                )
            )
        return results


def _payload_to_chunk(chunk_id: str, payload: dict[str, Any]) -> DocumentChunk:
    span = SourceSpan.model_validate(payload.get("source_span") or {})
    meta = DocumentMetadata(
        document_id=payload.get("document_id", ""),
        title=payload.get("title", ""),
        doc_type=payload.get("doc_type", "policy"),
        language=payload.get("language", "en"),
        organizational_scope=payload.get("organizational_scope") or None,
        access_scope=payload.get("access_scope", "public"),
        effective_from=payload.get("effective_from"),
        effective_to=payload.get("effective_to"),
    )
    return DocumentChunk(
        chunk_id=chunk_id,
        document_id=meta.document_id,
        text=payload.get("text", ""),
        source_span=span,
        metadata=meta,
    )
