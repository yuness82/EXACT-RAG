import uuid
from typing import Any
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.core.config import Settings, get_settings
from app.models.schemas import DocumentChunk
from app.retrieval.embeddings import EmbeddingProvider


class DenseRetriever:
    """Qdrant-backed dense vector retriever with metadata & access-scope filtering."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider | None = None,
        settings: Settings | None = None,
    ):
        self.settings = settings or get_settings()
        self.embedder = embedding_provider or EmbeddingProvider(self.settings)
        if self.settings.qdrant_in_memory:
            self.client = QdrantClient(":memory:")
        else:
            self.client = QdrantClient(
                url=self.settings.qdrant_url,
                api_key=self.settings.qdrant_api_key or None,
            )
        self.collection = self.settings.qdrant_collection
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        collections = [c.name for c in self.client.get_collections().collections]
        if self.collection not in collections:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(
                    size=self.embedder.dim, distance=Distance.COSINE
                ),
            )

    def index_chunks(self, chunks: list[DocumentChunk]) -> None:
        if not chunks:
            return
        vectors = self.embedder.embed_texts([c.text for c in chunks])
        points: list[PointStruct] = []
        for chunk, vec in zip(chunks, vectors, strict=True):
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.chunk_id))
            payload = {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "title": chunk.metadata.title,
                "doc_type": chunk.metadata.doc_type,
                "language": chunk.metadata.language,
                "organizational_scope": chunk.metadata.organizational_scope or "",
                "access_scope": chunk.metadata.access_scope,
                "effective_from": chunk.metadata.effective_from,
                "effective_to": chunk.metadata.effective_to,
                "text": chunk.text,
                "source_span": chunk.source_span.model_dump(),
            }
            points.append(PointStruct(id=point_id, vector=vec, payload=payload))
        self.client.upsert(collection_name=self.collection, points=points)

    def delete_document(self, document_id: str) -> None:
        self.client.delete(
            collection_name=self.collection,
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="document_id", match=MatchValue(value=document_id)
                    )
                ]
            ),
        )

    def search(
        self,
        query: str,
        top_k: int = 10,
        access_scopes: list[str] | None = None,
        metadata_filters: dict[str, Any] | None = None,
    ) -> list[tuple[str, float, dict[str, Any]]]:
        q_vec = self.embedder.embed_query(query)
        must_conditions: list[Any] = []
        if access_scopes and "admin" not in access_scopes:
            allowed = list(set(access_scopes) | {"public"})
            must_conditions.append(
                FieldCondition(key="access_scope", match=MatchAny(any=allowed))
            )
        if metadata_filters:
            for k, v in metadata_filters.items():
                if v is not None:
                    must_conditions.append(
                        FieldCondition(key=k, match=MatchValue(value=v))
                    )
        q_filter = Filter(must=must_conditions) if must_conditions else None
        results = self.client.query_points(
            collection_name=self.collection,
            query=q_vec,
            query_filter=q_filter,
            limit=top_k,
            with_payload=True,
        )
        output: list[tuple[str, float, dict[str, Any]]] = []
        for pt in results.points:
            payload = pt.payload or {}
            output.append((payload.get("chunk_id", str(pt.id)), float(pt.score), payload))
        return output
