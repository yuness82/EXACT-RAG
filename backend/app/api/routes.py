import json
import uuid
from pathlib import Path
from typing import Any

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    UploadFile,
)
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.api.dependencies import (
    get_ingestion_service,
    get_orchestrator,
    get_repository,
    get_retriever,
)
from app.core.config import get_settings
from app.core.security import verify_api_token
from app.evidence.repository import EvidenceRepository
from app.models.database import get_db, get_session_factory
from app.models.schemas import QueryRequest, QueryResponse
from app.orchestration.graph import ExactRagOrchestrator
from app.retrieval.hybrid_retriever import HybridRetriever
from app.services.ingestion_service import IngestionService

router = APIRouter(prefix="/api", dependencies=[Depends(verify_api_token)])

DATASETS_DIR = Path("data/datasets")
DATASETS_DIR.mkdir(parents=True, exist_ok=True)


class IngestTextRequest(BaseModel):
    title: str
    text: str = Field(min_length=10)
    document_id: str | None = None
    doc_type: str = "policy"
    effective_from: str | None = None
    effective_to: str | None = None
    authority: str | None = None
    organizational_scope: str | None = None
    version: str | None = None
    language: str = "auto"
    access_scope: str = "public"


class EvaluationRunRequest(BaseModel):
    dataset_name: str = "sample_bilingual_v1"
    methods: list[str] = Field(
        default_factory=lambda: ["naive_rag", "hybrid_rerank", "exact_rag"]
    )
    seed: int = 42


@router.post("/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    doc_type: str = Form(default="policy"),
    effective_from: str | None = Form(default=None),
    effective_to: str | None = Form(default=None),
    authority: str | None = Form(default=None),
    organizational_scope: str | None = Form(default=None),
    version: str | None = Form(default=None),
    language: str = Form(default="auto"),
    access_scope: str = Form(default="public"),
    db: Session = Depends(get_db),
    ingestion: IngestionService = Depends(get_ingestion_service),
) -> dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    meta, chunks, rules = ingestion.ingest_bytes(
        db=db,
        content=raw,
        filename=file.filename or "document.txt",
        title=title,
        doc_type=doc_type,
        effective_from=effective_from,
        effective_to=effective_to,
        authority=authority,
        organizational_scope=organizational_scope,
        version=version,
        language=language,
        access_scope=access_scope,
    )
    return {
        "document_id": meta.document_id,
        "title": meta.title,
        "language": meta.language,
        "chunks_indexed": len(chunks),
        "rules_extracted": len(rules),
        "rules": [r.model_dump() for r in rules],
    }


@router.post("/documents/ingest")
async def ingest_text_document(
    payload: IngestTextRequest,
    background_tasks: BackgroundTasks,
    ingestion: IngestionService = Depends(get_ingestion_service),
) -> dict[str, Any]:
    doc_id = payload.document_id or f"DOC_{uuid.uuid4().hex[:8].upper()}"

    def _run_bg() -> None:
        db = get_session_factory()()
        try:
            ingestion.ingest_bytes(
                db=db,
                content=payload.text.encode("utf-8"),
                filename=f"{doc_id}.txt",
                title=payload.title,
                document_id=doc_id,
                doc_type=payload.doc_type,
                effective_from=payload.effective_from,
                effective_to=payload.effective_to,
                authority=payload.authority,
                organizational_scope=payload.organizational_scope,
                version=payload.version,
                language=payload.language,
                access_scope=payload.access_scope,
            )
        finally:
            db.close()

    background_tasks.add_task(_run_bg)
    return {"status": "ACCEPTED", "document_id": doc_id}


@router.get("/documents")
async def list_documents(
    db: Session = Depends(get_db),
    repo: EvidenceRepository = Depends(get_repository),
) -> dict[str, Any]:
    return {"documents": repo.list_documents(db)}


@router.delete("/documents/{document_id}")
async def delete_document(
    document_id: str,
    db: Session = Depends(get_db),
    repo: EvidenceRepository = Depends(get_repository),
    retriever: HybridRetriever = Depends(get_retriever),
) -> dict[str, Any]:
    deleted = repo.delete_document(db, document_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found.")
    retriever.delete_document(document_id)
    return {"deleted": True, "document_id": document_id}


@router.post("/query", response_model=QueryResponse)
async def run_query(
    request: QueryRequest,
    db: Session = Depends(get_db),
    orchestrator: ExactRagOrchestrator = Depends(get_orchestrator),
    repo: EvidenceRepository = Depends(get_repository),
) -> QueryResponse:
    response = await orchestrator.run(request)
    repo.save_query_execution(db, response)
    return response


@router.get("/query/{query_id}/trace")
async def get_query_trace(
    query_id: str,
    db: Session = Depends(get_db),
    repo: EvidenceRepository = Depends(get_repository),
) -> dict[str, Any]:
    rec = repo.get_query_execution(db, query_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Query execution not found.")
    return {"query_id": query_id, "trace": rec.trace_json, "metrics": rec.metrics_json}


@router.get("/query/{query_id}/evidence")
async def get_query_evidence(
    query_id: str,
    db: Session = Depends(get_db),
    repo: EvidenceRepository = Depends(get_repository),
) -> dict[str, Any]:
    rec = repo.get_query_execution(db, query_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Query execution not found.")
    return {"query_id": query_id, "evidence": rec.evidence_json}


@router.get("/query/{query_id}/obligations")
async def get_query_obligations(
    query_id: str,
    db: Session = Depends(get_db),
    repo: EvidenceRepository = Depends(get_repository),
) -> dict[str, Any]:
    rec = repo.get_query_execution(db, query_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Query execution not found.")
    return {"query_id": query_id, "obligations": rec.obligations_json}


@router.get("/agents/status")
async def get_agents_status() -> dict[str, Any]:
    settings = get_settings()
    agents = [
        {"name": "QueryAnalyzerAgent", "role": "Case & condition extraction", "status": "READY"},
        {"name": "RuleRetrievalAgent", "role": "Hybrid dense+sparse rule retrieval", "status": "READY"},
        {"name": "DefeaterDiscoveryAgent", "role": "Defeasibility obligation generation", "status": "READY"},
        {"name": "ExceptionHunterAgent", "role": "Targeted exception & restriction search", "status": "READY"},
        {"name": "ApplicabilityVerifierAgent", "role": "Condition, date & scope verification", "status": "READY"},
        {"name": "CounterexampleAgent", "role": "Grounded counterevidence search", "status": "READY"},
        {"name": "PrecedenceResolverAgent", "role": "Supersession & conflict resolution", "status": "READY"},
        {"name": "ObligationController", "role": "Risk-aware priority & stopping policy", "status": "READY"},
        {"name": "GroundedAnswerGenerator", "role": "Evidence-grounded synthesis", "status": "READY"},
    ]
    return {"llm_provider": settings.llm_provider, "llm_model": settings.llm_model, "agents": agents}


@router.get("/system/health")
async def system_health(db: Session = Depends(get_db)) -> dict[str, Any]:
    settings = get_settings()
    db_ok = True
    try:
        db.execute("SELECT 1")  # type: ignore[arg-type]
    except Exception:
        from sqlalchemy import text

        db.execute(text("SELECT 1"))
    return {
        "status": "ok" if db_ok else "degraded",
        "app_name": settings.app_name,
        "llm_provider": settings.llm_provider,
        "embedding_provider": settings.embedding_provider,
        "qdrant_in_memory": settings.qdrant_in_memory,
    }


@router.post("/evaluation/datasets")
async def register_dataset(payload: dict[str, Any]) -> dict[str, Any]:
    name = payload.get("name") or f"dataset_{uuid.uuid4().hex[:6]}"
    path = DATASETS_DIR / f"{name}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"saved": True, "dataset_name": name, "path": str(path)}


@router.post("/evaluation/run")
async def run_evaluation(
    request: EvaluationRunRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    repo: EvidenceRepository = Depends(get_repository),
) -> dict[str, Any]:
    run_id = f"EVAL_{uuid.uuid4().hex[:8].upper()}"
    repo.save_evaluation_run(
        db,
        run_id=run_id,
        dataset_name=request.dataset_name,
        config=request.model_dump(),
        results={},
        status="RUNNING",
    )

    def _run_eval() -> None:
        from app.evaluation.runner import run_benchmark_suite

        session = get_session_factory()()
        try:
            results = run_benchmark_suite(
                dataset_name=request.dataset_name,
                methods=request.methods,
                seed=request.seed,
            )
            repo.save_evaluation_run(
                session,
                run_id=run_id,
                dataset_name=request.dataset_name,
                config=request.model_dump(),
                results=results,
                status="COMPLETED",
            )
        except Exception as exc:  # noqa: BLE001
            repo.save_evaluation_run(
                session,
                run_id=run_id,
                dataset_name=request.dataset_name,
                config=request.model_dump(),
                results={"error": str(exc)},
                status="FAILED",
            )
        finally:
            session.close()

    background_tasks.add_task(_run_eval)
    return {"run_id": run_id, "status": "RUNNING"}


@router.get("/evaluation/results")
async def get_evaluation_results(
    db: Session = Depends(get_db),
    repo: EvidenceRepository = Depends(get_repository),
) -> dict[str, Any]:
    return {"runs": repo.list_evaluation_runs(db)}
