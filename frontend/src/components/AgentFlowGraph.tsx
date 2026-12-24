import React, { useMemo } from "react";
import ReactFlow, { Background, Controls, Edge, Node } from "reactflow";
import "reactflow/dist/style.css";
import { AgentTraceEntry } from "../types";

interface Props {
  trace: AgentTraceEntry[];
}

const NODE_LAYOUT: Array<{ id: string; label: string; x: number; y: number }> = [
  { id: "QueryAnalyzerAgent", label: "1. Query Analyzer", x: 30, y: 120 },
  { id: "RuleRetrievalAgent", label: "2. Rule Retrieval", x: 220, y: 120 },
  { id: "DefeaterDiscoveryAgent", label: "3. Defeater Discovery", x: 410, y: 120 },
  { id: "ObligationController", label: "Obligation Controller", x: 620, y: 120 },
  { id: "ExceptionHunterAgent", label: "4. Exception Hunter", x: 620, y: 10 },
  { id: "ApplicabilityVerifierAgent", label: "5. Applicability Verifier", x: 840, y: 60 },
  { id: "CounterexampleAgent", label: "6. Counterexample Agent", x: 840, y: 180 },
  { id: "PrecedenceResolverAgent", label: "7. Precedence Resolver", x: 620, y: 240 },
  { id: "GroundedAnswerGenerator", label: "8. Answer Generator", x: 1050, y: 120 },
];

export const AgentFlowGraph: React.FC<Props> = ({ trace }) => {
  const executedCounts = useMemo(() => {
    const counts: Record<string, number> = {};
    trace.forEach((t) => {
      counts[t.agent_name] = (counts[t.agent_name] || 0) + 1;
    });
    return counts;
  }, [trace]);

  const nodes: Node[] = NODE_LAYOUT.map((n) => {
    const runs = executedCounts[n.id] || 0;
    const active = runs > 0;
    return {
      id: n.id,
      position: { x: n.x, y: n.y },
      data: {
        label: `${n.label}${active ? ` (${runs}x)` : ""}`,
      },
      style: {
        background: active ? "#0f766e" : "#1e293b",
        color: "#f8fafc",
        border: active ? "2px solid #2dd4bf" : "1px solid #475569",
        borderRadius: 8,
        padding: 10,
        fontSize: 12,
        fontWeight: 600,
        width: 175,
      },
    };
  });

  const edges: Edge[] = [
    { id: "e1", source: "QueryAnalyzerAgent", target: "RuleRetrievalAgent", animated: true },
    { id: "e2", source: "RuleRetrievalAgent", target: "DefeaterDiscoveryAgent", animated: true },
    { id: "e3", source: "DefeaterDiscoveryAgent", target: "ObligationController", animated: true },
    { id: "e4", source: "ObligationController", target: "ExceptionHunterAgent" },
    { id: "e5", source: "ObligationController", target: "ApplicabilityVerifierAgent" },
    { id: "e6", source: "ObligationController", target: "CounterexampleAgent" },
    { id: "e7", source: "ObligationController", target: "PrecedenceResolverAgent" },
    { id: "e8", source: "ObligationController", target: "GroundedAnswerGenerator", animated: true },
  ];

  return (
    <div style={{ height: 340, width: "100%", background: "#0f172a", borderRadius: 10, border: "1px solid #334155" }}>
      <ReactFlow nodes={nodes} edges={edges} fitView>
        <Background color="#334155" gap={16} />
        <Controls />
      </ReactFlow>
    </div>
  );
};
