import os
from typing import TypedDict, List, Dict, Any
from langgraph.graph import StateGraph, END
import psycopg
from pgvector.psycopg import register_vector

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/astramet")


class AuditState(TypedDict):
    bom_id: str
    raw_items: List[Dict[str, Any]]
    decomposed_elements: List[Dict[str, Any]]
    risk_scores: Dict[str, Any]
    mitigation_options: List[Dict[str, Any]]
    final_report: Dict[str, Any]


def bom_decomposer_node(state: AuditState) -> AuditState:
    return state


def trade_risk_node(state: AuditState) -> AuditState:
    return state


def sovereign_corridor_rag_node(state: AuditState) -> AuditState:
    return state


def synthesizer_node(state: AuditState) -> AuditState:
    return state


def build_audit_graph():
    workflow = StateGraph(AuditState)
    workflow.add_node("bom_decomposer", bom_decomposer_node)
    workflow.add_node("trade_risk", trade_risk_node)
    workflow.add_node("corridor_rag", sovereign_corridor_rag_node)
    workflow.add_node("synthesizer", synthesizer_node)

    workflow.set_entry_point("bom_decomposer")
    workflow.add_edge("bom_decomposer", "trade_risk")
    workflow.add_edge("trade_risk", "corridor_rag")
    workflow.add_edge("corridor_rag", "synthesizer")
    workflow.add_edge("synthesizer", END)

    return workflow.compile()


audit_graph = build_audit_graph()
