import time
import uuid
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from app.agents.answer_generator import GroundedAnswerGenerator
from app.agents.applicability_verifier import ApplicabilityVerifierAgent
from app.agents.counterexample_agent import CounterexampleAgent
from app.agents.defeater_discovery import DefeaterDiscoveryAgent
from app.agents.exception_hunter import ExceptionHunterAgent
from app.agents.precedence_resolver import PrecedenceResolverAgent
from app.agents.query_analyzer import QueryAnalyzerAgent
from app.agents.rule_retrieval import RuleRetrievalAgent
from app.controller.obligation_controller import ObligationController
from app.controller.priority_strategy import (
    FIFOPriorityStrategy,
    RiskAwarePriorityStrategy,
)
from app.controller.stopping_policy import StoppingPolicy
from app.core.config import Settings, get_settings
from app.core.llm import LLMClient
from app.models.schemas import (
    AgentTraceEntry,
    ApplicabilityDecision,
    ApplicabilityStatus,
    CaseAnalysis,
    DefeasibilityObligation,
    EvidenceItem,
    ExtractedRule,
    FinalAnswer,
    ObligationStatus,
    ObligationType,
    PrecedenceDecision,
    QueryRequest,
    QueryResponse,
)
from app.retrieval.hybrid_retriever import HybridRetriever


class ExactRagState(TypedDict, total=False):
    query_id: str
    query: str
    language: str
    case_facts: dict[str, Any]
    access_scopes: list[str]
    case_analysis: CaseAnalysis
    candidate_rules: list[ExtractedRule]
    obligations: list[DefeasibilityObligation]
    current_obligation_id: str | None
    evidence: list[EvidenceItem]
    applicability_decisions: list[ApplicabilityDecision]
    precedence_decisions: list[PrecedenceDecision]
    executed_queries: list[str]
    trace: list[AgentTraceEntry]
    iterations: int
    retrieval_calls: int
    tokens_used: int
    consecutive_empty_rounds: int
    start_time: float
    should_stop: bool
    stop_reason: str
    budget_exhausted: bool
    final_answer: FinalAnswer


class ExactRagOrchestrator:
    """LangGraph-based orchestration for EXACT-RAG with ablation switches."""

    def __init__(
        self,
        retriever: HybridRetriever,
        llm: LLMClient | None = None,
        settings: Settings | None = None,
        enable_defeater_discovery: bool = True,
        enable_exception_hunter: bool = True,
        enable_applicability_verifier: bool = True,
        enable_counterexample_agent: bool = True,
        enable_precedence_resolver: bool = True,
        enable_risk_prioritization: bool = True,
    ):
        self.settings = settings or get_settings()
        self.llm = llm or LLMClient(self.settings)
        self.retriever = retriever

        self.enable_defeater_discovery = enable_defeater_discovery
        self.enable_exception_hunter = enable_exception_hunter
        self.enable_applicability_verifier = enable_applicability_verifier
        self.enable_counterexample_agent = enable_counterexample_agent
        self.enable_precedence_resolver = enable_precedence_resolver

        self.query_analyzer = QueryAnalyzerAgent(self.llm)
        self.rule_retrieval = RuleRetrievalAgent(self.retriever)
        self.defeater_discovery = DefeaterDiscoveryAgent(
            self.llm, max_per_rule=self.settings.max_obligations_per_rule
        )
        self.exception_hunter = ExceptionHunterAgent(self.retriever)
        self.applicability_verifier = ApplicabilityVerifierAgent()
        self.counterexample_agent = CounterexampleAgent(self.retriever)
        self.precedence_resolver = PrecedenceResolverAgent()
        self.answer_generator = GroundedAnswerGenerator(self.llm)

        strategy = (
            RiskAwarePriorityStrategy()
            if enable_risk_prioritization
            else FIFOPriorityStrategy()
        )
        self.controller = ObligationController(priority_strategy=strategy)
        self.graph = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(ExactRagState)
        workflow.add_node("query_analyzer", self._node_query_analyzer)
        workflow.add_node("rule_retrieval", self._node_rule_retrieval)
        workflow.add_node("defeater_discovery", self._node_defeater_discovery)
        workflow.add_node("controller_select", self._node_controller_select)
        workflow.add_node("exception_hunter", self._node_exception_hunter)
        workflow.add_node("applicability_verifier", self._node_applicability_verifier)
        workflow.add_node("counterexample_agent", self._node_counterexample_agent)
        workflow.add_node("precedence_resolver", self._node_precedence_resolver)
        workflow.add_node("answer_generator", self._node_answer_generator)

        workflow.set_entry_point("query_analyzer")
        workflow.add_edge("query_analyzer", "rule_retrieval")
        workflow.add_edge("rule_retrieval", "defeater_discovery")
        workflow.add_edge("defeater_discovery", "controller_select")

        workflow.add_conditional_edges(
            "controller_select",
            self._route_obligation,
            {
                "exception_hunter": "exception_hunter",
                "applicability_verifier": "applicability_verifier",
                "counterexample_agent": "counterexample_agent",
                "precedence_resolver": "precedence_resolver",
                "answer_generator": "answer_generator",
            },
        )

        for worker in (
            "exception_hunter",
            "applicability_verifier",
            "counterexample_agent",
            "precedence_resolver",
        ):
            workflow.add_edge(worker, "controller_select")

        workflow.add_edge("answer_generator", END)
        return workflow.compile()

    def _route_obligation(self, state: ExactRagState) -> str:
        if state.get("should_stop"):
            return "answer_generator"
        oid = state.get("current_obligation_id")
        ob = next((o for o in state.get("obligations", []) if o.obligation_id == oid), None)
        if ob is None:
            return "answer_generator"
        if ob.obligation_type in (
            ObligationType.EXCEPTION_EXISTS,
            ObligationType.APPLICABILITY_RESTRICTED,
        ):
            return "exception_hunter" if self.enable_exception_hunter else "applicability_verifier"
        if ob.obligation_type in (
            ObligationType.MISSING_PREREQUISITE,
            ObligationType.SCOPE_MISMATCH,
            ObligationType.TEMPORAL_INVALIDITY,
        ):
            return "applicability_verifier" if self.enable_applicability_verifier else "exception_hunter"
        if ob.obligation_type == ObligationType.CONTRADICTORY_EVIDENCE:
            return "counterexample_agent" if self.enable_counterexample_agent else "exception_hunter"
        return "precedence_resolver" if self.enable_precedence_resolver else "counterexample_agent"

    async def run(self, request: QueryRequest) -> QueryResponse:
        query_id = f"Q_{uuid.uuid4().hex[:10].upper()}"
        self._stopping_policy = StoppingPolicy(
            max_iterations=request.max_iterations or self.settings.default_max_iterations,
            max_retrieval_calls=request.max_retrieval_calls
            or self.settings.default_max_retrieval_calls,
            max_tokens=request.max_tokens or self.settings.default_max_tokens,
            timeout_seconds=request.timeout_seconds
            or self.settings.default_timeout_seconds,
            critical_risk_threshold=self.settings.critical_risk_threshold,
            remaining_risk_threshold=self.settings.remaining_risk_threshold,
        )

        init_state: ExactRagState = {
            "query_id": query_id,
            "query": request.query,
            "language": request.language,
            "case_facts": request.case_facts,
            "access_scopes": request.access_scopes,
            "candidate_rules": [],
            "obligations": [],
            "current_obligation_id": None,
            "evidence": [],
            "applicability_decisions": [],
            "precedence_decisions": [],
            "executed_queries": [],
            "trace": [],
            "iterations": 0,
            "retrieval_calls": 0,
            "tokens_used": 0,
            "consecutive_empty_rounds": 0,
            "start_time": time.perf_counter(),
            "should_stop": False,
            "stop_reason": "",
            "budget_exhausted": False,
        }

        final_state = await self.graph.ainvoke(init_state)
        elapsed_ms = round((time.perf_counter() - init_state["start_time"]) * 1000, 2)

        return QueryResponse(
            query_id=query_id,
            query=request.query,
            case_analysis=final_state["case_analysis"],
            answer=final_state["final_answer"],
            obligations=final_state.get("obligations", []),
            evidence=final_state.get("evidence", []),
            trace=final_state.get("trace", []),
            metrics={
                "latency_ms": elapsed_ms,
                "tokens_used": final_state.get("tokens_used", 0),
                "retrieval_calls": final_state.get("retrieval_calls", 0),
                "iterations": final_state.get("iterations", 0),
                "agent_executions": len(final_state.get("trace", [])),
                "stop_reason": final_state.get("stop_reason", ""),
                "budget_exhausted": final_state.get("budget_exhausted", False),
            },
        )

    async def _node_query_analyzer(self, state: ExactRagState) -> dict[str, Any]:
        t0 = time.perf_counter()
        analysis, tokens = await self.query_analyzer.run(
            state["query"], state.get("language", "auto"), state.get("case_facts")
        )
        trace = list(state.get("trace", []))
        trace.append(
            AgentTraceEntry(
                step_index=len(trace) + 1,
                agent_name="QueryAnalyzerAgent",
                input_summary={"query": state["query"][:120]},
                output_summary={
                    "query_type": analysis.query_type,
                    "language": analysis.language,
                    "conditions": analysis.conditions,
                },
                execution_time_ms=round((time.perf_counter() - t0) * 1000, 2),
                tokens_used=tokens,
            )
        )
        return {
            "case_analysis": analysis,
            "tokens_used": state.get("tokens_used", 0) + tokens,
            "trace": trace,
        }

    async def _node_rule_retrieval(self, state: ExactRagState) -> dict[str, Any]:
        t0 = time.perf_counter()
        rules, ev_items, queries = await self.rule_retrieval.run(
            state["query"],
            state["case_analysis"],
            access_scopes=state.get("access_scopes"),
            top_k=self.settings.max_retrieved_chunks,
        )
        trace = list(state.get("trace", []))
        trace.append(
            AgentTraceEntry(
                step_index=len(trace) + 1,
                agent_name="RuleRetrievalAgent",
                input_summary={"entities": state["case_analysis"].entities},
                output_summary={"candidate_rules": len(rules), "evidence_items": len(ev_items)},
                execution_time_ms=round((time.perf_counter() - t0) * 1000, 2),
                retrieval_queries=queries,
                evidence_ids=[e.evidence_id for e in ev_items],
            )
        )
        return {
            "candidate_rules": rules,
            "evidence": ev_items,
            "executed_queries": list(set(state.get("executed_queries", []) + queries)),
            "retrieval_calls": state.get("retrieval_calls", 0) + len(queries),
            "trace": trace,
        }

    async def _node_defeater_discovery(self, state: ExactRagState) -> dict[str, Any]:
        t0 = time.perf_counter()
        if not self.enable_defeater_discovery:
            obligations, tokens = [], 0
        else:
            obligations, tokens = await self.defeater_discovery.run(
                state["query"], state["case_analysis"], state.get("candidate_rules", [])
            )
        trace = list(state.get("trace", []))
        trace.append(
            AgentTraceEntry(
                step_index=len(trace) + 1,
                agent_name="DefeaterDiscoveryAgent",
                input_summary={"candidate_rules": len(state.get("candidate_rules", []))},
                output_summary={"obligations_generated": len(obligations)},
                execution_time_ms=round((time.perf_counter() - t0) * 1000, 2),
                tokens_used=tokens,
            )
        )
        return {
            "obligations": obligations,
            "tokens_used": state.get("tokens_used", 0) + tokens,
            "trace": trace,
        }

    async def _node_controller_select(self, state: ExactRagState) -> dict[str, Any]:
        t0 = time.perf_counter()
        obligations = list(state.get("obligations", []))
        elapsed = time.perf_counter() - state["start_time"]
        decision = self._stopping_policy.evaluate(
            obligations=obligations,
            precedence_decisions=state.get("precedence_decisions", []),
            iterations=state.get("iterations", 0),
            retrieval_calls=state.get("retrieval_calls", 0),
            tokens_used=state.get("tokens_used", 0),
            elapsed_seconds=elapsed,
            consecutive_empty_rounds=state.get("consecutive_empty_rounds", 0),
        )
        chosen = None if decision.should_stop else self.controller.select_next(obligations)
        if chosen is None and not decision.should_stop:
            decision.should_stop = True
            decision.reason = "No unresolved obligations remaining."

        trace = list(state.get("trace", []))
        trace.append(
            AgentTraceEntry(
                step_index=len(trace) + 1,
                agent_name="ObligationController",
                input_summary={"iteration": state.get("iterations", 0)},
                output_summary={
                    "should_stop": decision.should_stop,
                    "reason": decision.reason,
                    "selected_obligation": chosen.obligation_id if chosen else None,
                    "priority_score": chosen.priority_score if chosen else None,
                },
                execution_time_ms=round((time.perf_counter() - t0) * 1000, 2),
            )
        )
        return {
            "obligations": obligations,
            "current_obligation_id": chosen.obligation_id if chosen else None,
            "should_stop": decision.should_stop,
            "stop_reason": decision.reason,
            "budget_exhausted": decision.budget_exhausted,
            "iterations": state.get("iterations", 0) + 1,
            "trace": trace,
        }

    async def _node_exception_hunter(self, state: ExactRagState) -> dict[str, Any]:
        t0 = time.perf_counter()
        obligations = list(state["obligations"])
        ob = next(o for o in obligations if o.obligation_id == state["current_obligation_id"])
        executed = set(state.get("executed_queries", []))

        new_ev, queries, found_exc, summary = await self.exception_hunter.run(
            ob, state["case_analysis"], executed, access_scopes=state.get("access_scopes")
        )
        new_status = (
            ObligationStatus.DEFEATED
            if found_exc
            else (ObligationStatus.SUPPORTED if new_ev else ObligationStatus.INCONCLUSIVE)
        )
        self.controller.transition(
            ob, new_status, summary, [e.evidence_id for e in new_ev], queries
        )
        evidence = _merge_evidence(state.get("evidence", []), new_ev)
        empty_rounds = 0 if new_ev else state.get("consecutive_empty_rounds", 0) + 1

        trace = list(state.get("trace", []))
        trace.append(
            AgentTraceEntry(
                step_index=len(trace) + 1,
                agent_name="ExceptionHunterAgent",
                input_summary={"obligation_id": ob.obligation_id},
                output_summary={"new_status": new_status.value, "found_exception": found_exc},
                execution_time_ms=round((time.perf_counter() - t0) * 1000, 2),
                retrieval_queries=queries,
                evidence_ids=[e.evidence_id for e in new_ev],
            )
        )
        return {
            "obligations": obligations,
            "evidence": evidence,
            "executed_queries": list(executed | set(queries)),
            "retrieval_calls": state.get("retrieval_calls", 0) + len(queries),
            "consecutive_empty_rounds": empty_rounds,
            "trace": trace,
        }

    async def _node_applicability_verifier(self, state: ExactRagState) -> dict[str, Any]:
        t0 = time.perf_counter()
        obligations = list(state["obligations"])
        ob = next(o for o in obligations if o.obligation_id == state["current_obligation_id"])
        rule = next(
            (r for r in state.get("candidate_rules", []) if r.rule_id == ob.target_rule_id),
            None,
        )
        decisions = list(state.get("applicability_decisions", []))
        if rule is None:
            self.controller.transition(
                ob, ObligationStatus.INCONCLUSIVE, "Target rule not found for applicability check."
            )
        else:
            dec = await self.applicability_verifier.run(
                rule, state["case_analysis"], state.get("evidence", [])
            )
            decisions.append(dec)
            if dec.status == ApplicabilityStatus.NOT_APPLICABLE:
                self.controller.transition(ob, ObligationStatus.DEFEATED, dec.explanation, dec.evidence_ids)
            elif dec.status == ApplicabilityStatus.APPLICABLE:
                self.controller.transition(ob, ObligationStatus.SUPPORTED, dec.explanation, dec.evidence_ids)
            else:
                self.controller.transition(ob, ObligationStatus.INCONCLUSIVE, dec.explanation, dec.evidence_ids)

        trace = list(state.get("trace", []))
        trace.append(
            AgentTraceEntry(
                step_index=len(trace) + 1,
                agent_name="ApplicabilityVerifierAgent",
                input_summary={"obligation_id": ob.obligation_id, "rule_id": ob.target_rule_id},
                output_summary={"obligation_status": ob.status.value},
                execution_time_ms=round((time.perf_counter() - t0) * 1000, 2),
            )
        )
        return {
            "obligations": obligations,
            "applicability_decisions": decisions,
            "trace": trace,
        }

    async def _node_counterexample_agent(self, state: ExactRagState) -> dict[str, Any]:
        t0 = time.perf_counter()
        obligations = list(state["obligations"])
        ob = next(o for o in obligations if o.obligation_id == state["current_obligation_id"])
        executed = set(state.get("executed_queries", []))

        new_ev, queries, found_ctr, summary = await self.counterexample_agent.run(
            ob, state["case_analysis"], executed, access_scopes=state.get("access_scopes")
        )
        new_status = ObligationStatus.DEFEATED if found_ctr else ObligationStatus.SUPPORTED
        self.controller.transition(
            ob, new_status, summary, [e.evidence_id for e in new_ev], queries
        )
        evidence = _merge_evidence(state.get("evidence", []), new_ev)
        empty_rounds = 0 if new_ev else state.get("consecutive_empty_rounds", 0) + 1

        trace = list(state.get("trace", []))
        trace.append(
            AgentTraceEntry(
                step_index=len(trace) + 1,
                agent_name="CounterexampleAgent",
                input_summary={"obligation_id": ob.obligation_id},
                output_summary={"new_status": new_status.value, "found_counter": found_ctr},
                execution_time_ms=round((time.perf_counter() - t0) * 1000, 2),
                retrieval_queries=queries,
                evidence_ids=[e.evidence_id for e in new_ev],
            )
        )
        return {
            "obligations": obligations,
            "evidence": evidence,
            "executed_queries": list(executed | set(queries)),
            "retrieval_calls": state.get("retrieval_calls", 0) + len(queries),
            "consecutive_empty_rounds": empty_rounds,
            "trace": trace,
        }

    async def _node_precedence_resolver(self, state: ExactRagState) -> dict[str, Any]:
        t0 = time.perf_counter()
        obligations = list(state["obligations"])
        ob = next(o for o in obligations if o.obligation_id == state["current_obligation_id"])
        rules = state.get("candidate_rules", [])
        target = next((r for r in rules if r.rule_id == ob.target_rule_id), None)
        others = [r for r in rules if r.rule_id != ob.target_rule_id]
        decisions = list(state.get("precedence_decisions", []))

        if target and others:
            dec = await self.precedence_resolver.run(
                target, others[0], state.get("evidence", [])
            )
            decisions.append(dec)
            if not dec.resolved:
                self.controller.transition(ob, ObligationStatus.INCONCLUSIVE, dec.reason, dec.evidence_ids)
            elif dec.winner_rule_id != target.rule_id:
                self.controller.transition(ob, ObligationStatus.DEFEATED, dec.reason, dec.evidence_ids)
            else:
                self.controller.transition(ob, ObligationStatus.SUPPORTED, dec.reason, dec.evidence_ids)
        else:
            self.controller.transition(
                ob, ObligationStatus.SUPPORTED, "No competing rule retrieved to challenge precedence."
            )

        trace = list(state.get("trace", []))
        trace.append(
            AgentTraceEntry(
                step_index=len(trace) + 1,
                agent_name="PrecedenceResolverAgent",
                input_summary={"obligation_id": ob.obligation_id},
                output_summary={"obligation_status": ob.status.value},
                execution_time_ms=round((time.perf_counter() - t0) * 1000, 2),
            )
        )
        return {
            "obligations": obligations,
            "precedence_decisions": decisions,
            "trace": trace,
        }

    async def _node_answer_generator(self, state: ExactRagState) -> dict[str, Any]:
        t0 = time.perf_counter()
        answer, tokens = await self.answer_generator.run(
            query=state["query"],
            case_analysis=state["case_analysis"],
            evidence=state.get("evidence", []),
            obligations=state.get("obligations", []),
            applicability_decisions=state.get("applicability_decisions", []),
            precedence_decisions=state.get("precedence_decisions", []),
            budget_exhausted=state.get("budget_exhausted", False),
        )
        trace = list(state.get("trace", []))
        trace.append(
            AgentTraceEntry(
                step_index=len(trace) + 1,
                agent_name="GroundedAnswerGenerator",
                input_summary={"evidence_count": len(state.get("evidence", []))},
                output_summary={"verification_status": answer.verification_status.value},
                execution_time_ms=round((time.perf_counter() - t0) * 1000, 2),
                tokens_used=tokens,
            )
        )
        return {
            "final_answer": answer,
            "tokens_used": state.get("tokens_used", 0) + tokens,
            "trace": trace,
        }


def _merge_evidence(
    existing: list[EvidenceItem], incoming: list[EvidenceItem]
) -> list[EvidenceItem]:
    seen_texts = {(e.document_id, e.source_span.start_offset) for e in existing}
    merged = list(existing)
    for item in incoming:
        key = (item.document_id, item.source_span.start_offset)
        if key not in seen_texts:
            seen_texts.add(key)
            merged.append(item)
    return merged
