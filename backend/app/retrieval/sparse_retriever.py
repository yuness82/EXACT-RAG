from typing import Any
from rank_bm25 import BM25Okapi

from app.core.security import check_access_scope
from app.core.text_utils import tokenize_bilingual
from app.models.schemas import DocumentChunk


class SparseRetriever:
    """BM25 sparse retriever with bilingual English/Persian tokenization."""

    def __init__(self) -> None:
        self._chunks: dict[str, DocumentChunk] = {}
        self._chunk_ids: list[str] = []
        self._tokenized_corpus: list[list[str]] = []
        self._bm25: BM25Okapi | None = None

    def index_chunks(self, chunks: list[DocumentChunk]) -> None:
        for chunk in chunks:
            self._chunks[chunk.chunk_id] = chunk
        self._rebuild()

    def delete_document(self, document_id: str) -> None:
        to_delete = [
            cid for cid, ch in self._chunks.items() if ch.document_id == document_id
        ]
        for cid in to_delete:
            del self._chunks[cid]
        self._rebuild()

    def _rebuild(self) -> None:
        self._chunk_ids = list(self._chunks.keys())
        self._tokenized_corpus = [
            tokenize_bilingual(self._chunks[cid].text, remove_stopwords=True)
            or ["empty"]
            for cid in self._chunk_ids
        ]
        self._bm25 = BM25Okapi(self._tokenized_corpus) if self._chunk_ids else None

    def search(
        self,
        query: str,
        top_k: int = 10,
        access_scopes: list[str] | None = None,
        metadata_filters: dict[str, Any] | None = None,
    ) -> list[tuple[str, float, DocumentChunk]]:
        if not self._bm25 or not self._chunk_ids:
            return []
        q_tokens = tokenize_bilingual(query, remove_stopwords=True)
        if not q_tokens:
            return []
        scores = self._bm25.get_scores(q_tokens)
        scored: list[tuple[str, float, DocumentChunk]] = []
        scopes = access_scopes or ["public"]

        for cid, score in zip(self._chunk_ids, scores, strict=True):
            if score <= 0:
                continue
            chunk = self._chunks[cid]
            if not check_access_scope(chunk.metadata.access_scope, scopes):
                continue
            if metadata_filters and not _matches_filters(chunk, metadata_filters):
                continue
            scored.append((cid, float(score), chunk))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def get_chunk(self, chunk_id: str) -> DocumentChunk | None:
        return self._chunks.get(chunk_id)


def _matches_filters(chunk: DocumentChunk, filters: dict[str, Any]) -> bool:
    meta = chunk.metadata.model_dump()
    for k, v in filters.items():
        if v is not None and meta.get(k) != v:
            return False
    return True
