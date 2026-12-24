from functools import lru_cache
from app.core.config import get_settings
from app.core.llm import LLMClient
from app.evidence.repository import EvidenceRepository
from app.models.database import get_session_factory, init_db
from app.orchestration.graph import ExactRagOrchestrator
from app.retrieval.hybrid_retriever import HybridRetriever
from app.services.ingestion_service import IngestionService


@lru_cache
def get_retriever() -> HybridRetriever:
    init_db()
    retriever = HybridRetriever(settings=get_settings())
    # Rebuild sparse/in-memory index from persisted chunks on startup
    db = get_session_factory()()
    try:
        chunks = EvidenceRepository().load_all_chunks(db)
        if chunks:
            retriever.index_chunks(chunks)
    finally:
        db.close()
    return retriever


@lru_cache
def get_repository() -> EvidenceRepository:
    return EvidenceRepository()


@lru_cache
def get_ingestion_service() -> IngestionService:
    return IngestionService(retriever=get_retriever(), repository=get_repository())


@lru_cache
def get_orchestrator() -> ExactRagOrchestrator:
    settings = get_settings()
    return ExactRagOrchestrator(
        retriever=get_retriever(),
        llm=LLMClient(settings),
        settings=settings,
    )
