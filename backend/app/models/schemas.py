from datetime import datetime, timezone
from enum import Enum
from typing import Any
from pydantic import BaseModel, Field


class SourceSpan(BaseModel):
    page: int | None = None
    section: str | None = None
    article: str | None = None
    paragraph: int | None = None
    start_offset: int = 0
    end_offset: int = 0


class DocumentMetadata(BaseModel):
    document_id: str
    title: str
    doc_type: str = "policy"
    publication_date: str | None = None
    effective_from: str | None = None
    effective_to: str | None = None
    authority: str | None = None
    organizational_scope: str | None = None
    version: str | None = None
    language: str = "en"
    access_scope: str = "public"


class DocumentChunk(BaseModel):
    chunk_id: str
    document_id: str
    text: str
    source_span: SourceSpan
    metadata: DocumentMetadata


class RuleCondition(BaseModel):
    field: str
    operator: str
    value: Any
    explicit: bool = True


class RuleException(BaseModel):
    condition: str
    description: str | None = None
    explicit: bool = True


class ExtractedRule(BaseModel):
    rule_id: str
    rule_text: str
    rule_type: str = "general_rule"
    conditions: list[RuleCondition] = Field(default_factory=list)
    exceptions: list[RuleException] = Field(default_factory=list)
    scope: dict[str, Any] = Field(default_factory=dict)
    effective_from: str | None = None
    effective_to: str | None = None
    authority: str | None = None
    source_document_id: str
    source_span: SourceSpan
    extraction_confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    human_review_required: bool = False
    explicit_facts: list[str] = Field(default_factory=list)
    inferred_facts: list[str] = Field(default_factory=list)
    provenance: str = "rule_extractor_v1"


class CaseAnalysis(BaseModel):
    query_type: str = "general"
    language: str = "en"
    entities: list[str] = Field(default_factory=list)
    conditions: dict[str, Any] = Field(default_factory=dict)
    temporal_constraints: dict[str, Any] = Field(default_factory=dict)
    missing_information: list[str] = Field(default_factory=list)
    required_evidence_types: list[str] = Field(default_factory=list)


class ObligationType(str, Enum):
    EXCEPTION_EXISTS = "EXCEPTION_EXISTS"
    APPLICABILITY_RESTRICTED = "APPLICABILITY_RESTRICTED"
    TEMPORAL_INVALIDITY = "TEMPORAL_INVALIDITY"
    SUPERSEDED_RULE = "SUPERSEDED_RULE"
    CONTRADICTORY_EVIDENCE = "CONTRADICTORY_EVIDENCE"
    MISSING_PREREQUISITE = "MISSING_PREREQUISITE"
    SCOPE_MISMATCH = "SCOPE_MISMATCH"
    AUTHORITY_CONFLICT = "AUTHORITY_CONFLICT"


class ObligationStatus(str, Enum):
    UNRESOLVED = "UNRESOLVED"
    SEARCHING = "SEARCHING"
    SUPPORTED = "SUPPORTED"
    DEFEATED = "DEFEATED"
    INCONCLUSIVE = "INCONCLUSIVE"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class ObligationTransition(BaseModel):
    from_status: ObligationStatus | None = None
    to_status: ObligationStatus
    reason: str
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class DefeasibilityObligation(BaseModel):
    obligation_id: str
    target_rule_id: str
    obligation_type: ObligationType
    search_intent: str
    risk: float = Field(ge=0.0, le=1.0)
    expected_information_gain: float = Field(default=0.7, ge=0.0, le=1.0)
    retrieval_cost: float = Field(default=0.5, ge=0.1, le=1.0)
    priority_score: float = 0.0
    status: ObligationStatus = ObligationStatus.UNRESOLVED
    evidence_ids: list[str] = Field(default_factory=list)
    search_queries: list[str] = Field(default_factory=list)
    resolution_reason: str = ""
    history: list[ObligationTransition] = Field(default_factory=list)


class EvidenceType(str, Enum):
    SUPPORTING_RULE = "SUPPORTING_RULE"
    EXCEPTION = "EXCEPTION"
    RESTRICTION = "RESTRICTION"
    COUNTEREVIDENCE = "COUNTEREVIDENCE"
    AMENDMENT = "AMENDMENT"
    CONTEXT = "CONTEXT"


class EvidenceItem(BaseModel):
    evidence_id: str
    document_id: str
    document_title: str = ""
    text: str
    source_span: SourceSpan
    related_rule_ids: list[str] = Field(default_factory=list)
    evidence_type: EvidenceType = EvidenceType.CONTEXT
    retrieval_method: str = "hybrid"
    similarity_score: float = 0.0
    rerank_score: float = 0.0
    associated_obligation_ids: list[str] = Field(default_factory=list)
    validation_status: str = "UNVERIFIED"
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    provenance: dict[str, Any] = Field(default_factory=dict)


class ApplicabilityStatus(str, Enum):
    APPLICABLE = "APPLICABLE"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    PARTIALLY_APPLICABLE = "PARTIALLY_APPLICABLE"
    UNKNOWN = "UNKNOWN"


class ApplicabilityDecision(BaseModel):
    rule_id: str
    status: ApplicabilityStatus
    matched_conditions: list[str] = Field(default_factory=list)
    violated_conditions: list[str] = Field(default_factory=list)
    missing_conditions: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    explanation: str


class PrecedenceDecision(BaseModel):
    rule_a_id: str
    rule_b_id: str
    winner_rule_id: str | None = None
    resolved: bool = False
    policy_used: str = "explicit_supersession_then_specificity_then_date"
    reason: str
    evidence_ids: list[str] = Field(default_factory=list)


class AnswerStatus(str, Enum):
    SUPPORTED = "SUPPORTED"
    SUPPORTED_WITH_CONDITIONS = "SUPPORTED_WITH_CONDITIONS"
    DEFEATED = "DEFEATED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    CONFLICTING_EVIDENCE = "CONFLICTING_EVIDENCE"


class Citation(BaseModel):
    evidence_id: str
    document_id: str
    document_title: str = ""
    page: int | None = None
    section: str | None = None
    article: str | None = None
    start_offset: int = 0
    end_offset: int = 0
    excerpt: str = ""


class FinalAnswer(BaseModel):
    direct_answer: str
    verification_status: AnswerStatus
    supporting_evidence: list[Citation] = Field(default_factory=list)
    relevant_exceptions: list[str] = Field(default_factory=list)
    conditions_and_limitations: list[str] = Field(default_factory=list)
    conflicting_evidence: list[str] = Field(default_factory=list)
    unresolved_uncertainties: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    confidence_note: str = ""


class AgentTraceEntry(BaseModel):
    step_index: int
    agent_name: str
    input_summary: dict[str, Any] = Field(default_factory=dict)
    output_summary: dict[str, Any] = Field(default_factory=dict)
    execution_time_ms: float = 0.0
    tokens_used: int = 0
    retrieval_queries: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    error: str | None = None
    retry_count: int = 0
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class QueryRequest(BaseModel):
    query: str = Field(min_length=2)
    language: str = "auto"
    case_facts: dict[str, Any] = Field(default_factory=dict)
    access_scopes: list[str] = Field(default_factory=lambda: ["public"])
    max_iterations: int | None = None
    max_retrieval_calls: int | None = None
    max_tokens: int | None = None
    timeout_seconds: float | None = None


class QueryResponse(BaseModel):
    query_id: str
    query: str
    case_analysis: CaseAnalysis
    answer: FinalAnswer
    obligations: list[DefeasibilityObligation] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    trace: list[AgentTraceEntry] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
