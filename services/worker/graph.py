from __future__ import annotations

import csv
import io
import json
import os
import re
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langgraph.graph import END, START, StateGraph

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parents[2]
ALLOYS_PATH = ROOT_DIR / "data" / "seed" / "alloys_composition.json"
RISK_CSV_PATH = ROOT_DIR / "data" / "seed" / "critical_minerals_risk.csv"
KB_PATH = ROOT_DIR / "data" / "knowledge_base" / "india_sovereign_corridors.md"

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")
GEMINI_EMBED_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
EMBED_DIM = 768


class AstraMetState(TypedDict, total=False):
    bom_name: str
    bom_csv_text: str
    bom_rows: list[dict[str, Any]]
    total_mass_kg: float
    elemental_breakdown: list[dict[str, Any]]
    unmatched_alloys: list[str]
    risk_findings: list[dict[str, Any]]
    overall_risk_score: float
    risk_tier: str
    rag_backend: str
    rag_passages: list[dict[str, Any]]
    executive_report: str
    agent_trace: list[str]


def _load_alloys() -> dict[str, Any]:
    return json.loads(ALLOYS_PATH.read_text(encoding="utf-8"))


def _load_risk_table() -> dict[str, dict[str, Any]]:
    with RISK_CSV_PATH.open(encoding="utf-8") as f:
        return {row["symbol"].strip(): row for row in csv.DictReader(f)}


def _normalize_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _extract_float(row: dict[str, str], candidates: list[str], default: float = 0.0) -> float:
    for key in candidates:
        if key in row and str(row[key]).strip():
            try:
                return float(str(row[key]).strip())
            except ValueError:
                continue
    return default


def _extract_str(row: dict[str, str], candidates: list[str], default: str = "") -> str:
    for key in candidates:
        if key in row and str(row[key]).strip():
            return str(row[key]).strip()
    return default


# ---------------------------------------------------------------------------
# AGENT 1: Stoichiometric Mass-Balance Calculator
# ---------------------------------------------------------------------------
def stoichiometry_agent(state: AstraMetState) -> AstraMetState:
    alloys = _load_alloys()
    alloy_lookup = {_normalize_key(k): k for k in alloys}

    reader = csv.DictReader(io.StringIO(state["bom_csv_text"]))
    normalized_rows: list[dict[str, Any]] = []
    element_mass_kg: dict[str, float] = {}
    unmatched: list[str] = []
    total_mass = 0.0

    for raw in reader:
        row = {k.strip().lower(): (v or "").strip() for k, v in raw.items() if k}
        part = _extract_str(row, ["part_name", "component", "component_name", "part", "item"], "Unknown Part")
        alloy_raw = _extract_str(row, ["alloy_or_material", "alloy", "alloy_name", "material", "material_grade", "grade"], "")
        qty = _extract_float(row, ["quantity", "qty", "units", "count"], 1.0)
        unit_mass = _extract_float(row, ["unit_mass_kg", "mass_kg", "weight_kg", "unit_weight_kg"], 0.0)
        total_row_mass = _extract_float(row, ["total_mass_kg", "total_weight_kg"], unit_mass * qty)
        if total_row_mass == 0.0 and unit_mass > 0.0:
            total_row_mass = unit_mass * qty

        canonical = alloy_lookup.get(_normalize_key(alloy_raw))
        normalized_rows.append({
            "part": part,
            "alloy_input": alloy_raw,
            "alloy_matched": canonical,
            "mass_kg": round(total_row_mass, 4),
        })
        total_mass += total_row_mass

        if not canonical:
            if alloy_raw:
                unmatched.append(alloy_raw)
            continue

        for symbol, pct in alloys[canonical]["elements_pct"].items():
            mass = total_row_mass * (float(pct) / 100.0)
            element_mass_kg[symbol] = element_mass_kg.get(symbol, 0.0) + mass

    breakdown = []
    for sym, mass in sorted(element_mass_kg.items(), key=lambda x: x[1], reverse=True):
        share = (mass / total_mass * 100.0) if total_mass > 0 else 0.0
        breakdown.append({
            "symbol": sym,
            "mass_kg": round(mass, 4),
            "bom_share_pct": round(share, 2),
        })

    trace = list(state.get("agent_trace", []))
    trace.append(
        f"Agent 1 (Stoichiometry): Parsed {len(normalized_rows)} BOM lines "
        f"({round(total_mass, 2)} kg total) into {len(breakdown)} elements."
    )

    return {
        "bom_rows": normalized_rows,
        "total_mass_kg": round(total_mass, 4),
        "elemental_breakdown": breakdown,
        "unmatched_alloys": sorted(set(unmatched)),
        "agent_trace": trace,
    }


# ---------------------------------------------------------------------------
# AGENT 2: Sovereign Critical-Mineral Risk Scorer
# ---------------------------------------------------------------------------
def risk_scoring_agent(state: AstraMetState) -> AstraMetState:
    risk_table = _load_risk_table()
    findings: list[dict[str, Any]] = []

    weighted_sum = 0.0
    critical_mass = 0.0
    peak_risk = 0.0

    for item in state.get("elemental_breakdown", []):
        sym = item["symbol"]
        if sym not in risk_table:
            continue
        r = risk_table[sym]
        score = float(r["risk_score"])
        mass = float(item["mass_kg"])
        export_ctrl = str(r["export_control_active"]).strip().lower() in {"true", "1", "yes"}

        findings.append({
            "symbol": sym,
            "name": r["name"],
            "mass_kg": mass,
            "bom_share_pct": item["bom_share_pct"],
            "india_import_reliance_pct": float(r["india_import_reliance_pct"]),
            "top_refining_share_pct": float(r["top_refining_share_pct"]),
            "export_control_active": export_ctrl,
            "risk_score": int(round(score)),
            "primary_bottleneck": r["primary_bottleneck"],
        })

        weighted_sum += score * mass
        critical_mass += mass
        peak_risk = max(peak_risk, score)

    findings.sort(key=lambda x: (x["risk_score"], x["mass_kg"]), reverse=True)

    weighted_avg = (weighted_sum / critical_mass) if critical_mass > 0 else 0.0
    overall = round(0.6 * weighted_avg + 0.4 * peak_risk, 1) if findings else 0.0

    if overall >= 80:
        tier = "CRITICAL"
    elif overall >= 65:
        tier = "HIGH"
    elif overall >= 45:
        tier = "MODERATE"
    else:
        tier = "LOW"

    trace = list(state.get("agent_trace", []))
    top_syms = ", ".join(f["symbol"] for f in findings[:4]) or "None"
    trace.append(
        f"Agent 2 (Risk Scorer): Matched {len(findings)} critical minerals "
        f"(Top: {top_syms}); Overall Risk = {overall}/100 ({tier})."
    )

    return {
        "risk_findings": findings,
        "overall_risk_score": overall,
        "risk_tier": tier,
        "agent_trace": trace,
    }


# ---------------------------------------------------------------------------
# AGENT 3: Sovereign Corridor RAG Retriever (pgvector + in-memory fallback)
# ---------------------------------------------------------------------------
def _chunk_markdown(text: str) -> list[dict[str, str]]:
    sections = re.split(r"(?m)^(?=#{1,3}\s+)", text.strip())
    chunks = []
    for idx, sec in enumerate(sections):
        cleaned = sec.strip()
        if not cleaned:
            continue
        first_line = cleaned.splitlines()[0].lstrip("#").strip()
        chunks.append({"id": f"kb_{idx}", "title": first_line[:120], "content": cleaned})
    return chunks or [{"id": "kb_0", "title": "India Sovereign Corridors", "content": text.strip()}]


def _query_pgvector(
    db_url: str,
    chunks: list[dict[str, str]],
    chunk_vecs: list[list[float]],
    query_vec: list[float],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    import psycopg
    from pgvector.psycopg import register_vector

    with psycopg.connect(db_url, connect_timeout=3) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS sovereign_kb_chunks (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                embedding vector({EMBED_DIM})
            )
            """
        )
        for ch, vec in zip(chunks, chunk_vecs):
            conn.execute(
                """
                INSERT INTO sovereign_kb_chunks (id, title, content, embedding)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE
                SET title = EXCLUDED.title, content = EXCLUDED.content, embedding = EXCLUDED.embedding
                """,
                (ch["id"], ch["title"], ch["content"], vec),
            )
        conn.commit()

        rows = conn.execute(
            """
            SELECT id, title, content, 1 - (embedding <=> %s::vector) AS similarity
            FROM sovereign_kb_chunks
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (query_vec, query_vec, top_k),
        ).fetchall()

    return [
        {"id": r[0], "title": r[1], "content": r[2], "similarity": round(float(r[3]), 4)}
        for r in rows
    ]


def _query_in_memory(
    chunks: list[dict[str, str]],
    chunk_vecs: list[list[float]],
    query_vec: list[float],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    q = np.array(query_vec, dtype=np.float32)
    q_norm = np.linalg.norm(q) or 1.0
    scored = []
    for ch, vec in zip(chunks, chunk_vecs):
        v = np.array(vec, dtype=np.float32)
        sim = float(np.dot(q, v) / (q_norm * (np.linalg.norm(v) or 1.0)))
        scored.append({**ch, "similarity": round(sim, 4)})
    scored.sort(key=lambda x: x["similarity"], reverse=True)
    return scored[:top_k]


def corridor_rag_agent(state: AstraMetState) -> AstraMetState:
    kb_text = KB_PATH.read_text(encoding="utf-8")
    chunks = _chunk_markdown(kb_text)

    top_minerals = state.get("risk_findings", [])[:5]
    query_terms = ", ".join(f"{m['name']} ({m['symbol']})" for m in top_minerals) or "aerospace critical minerals"
    query = (
        f"India sovereign sourcing corridors, domestic refining, strategic reserves, and "
        f"export-control mitigation for {query_terms} in {state.get('bom_name', 'aerospace BOM')}."
    )

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    db_url = os.getenv("DATABASE_URL")
    backend = "lexical_fallback"
    passages: list[dict[str, Any]] = []

    if api_key:
        embedder = GoogleGenerativeAIEmbeddings(
            model=GEMINI_EMBED_MODEL,
            output_dimensionality=EMBED_DIM,
        )
        chunk_vecs = embedder.embed_documents([c["content"] for c in chunks])
        query_vec = embedder.embed_query(query)

        if db_url:
            try:
                passages = _query_pgvector(db_url, chunks, chunk_vecs, query_vec, top_k=3)
                backend = "pgvector"
            except Exception:
                passages = _query_in_memory(chunks, chunk_vecs, query_vec, top_k=3)
                backend = "in_memory_gemini_embeddings"
        else:
            passages = _query_in_memory(chunks, chunk_vecs, query_vec, top_k=3)
            backend = "in_memory_gemini_embeddings"
    else:
        keywords = {m["name"].lower() for m in top_minerals} | {m["symbol"].lower() for m in top_minerals}
        scored = []
        for ch in chunks:
            text_l = ch["content"].lower()
            hits = sum(1 for kw in keywords if kw in text_l)
            scored.append({**ch, "similarity": float(hits)})
        scored.sort(key=lambda x: x["similarity"], reverse=True)
        passages = scored[:3]

    trace = list(state.get("agent_trace", []))
    trace.append(f"Agent 3 (Corridor RAG): Retrieved {len(passages)} corridors via {backend}.")

    return {
        "rag_backend": backend,
        "rag_passages": passages,
        "agent_trace": trace,
    }


# ---------------------------------------------------------------------------
# AGENT 4: Sovereign Strategy & Executive Report Generator
# ---------------------------------------------------------------------------
def report_generator_agent(state: AstraMetState) -> AstraMetState:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    findings = state.get("risk_findings", [])
    passages = state.get("rag_passages", [])

    if not api_key:
        top_lines = "\n".join(
            f"- **{f['name']} ({f['symbol']})**: {f['mass_kg']} kg | Risk {f['risk_score']}/100 | "
            f"Import Reliance {f['india_import_reliance_pct']}% | Bottleneck: {f['primary_bottleneck']}"
            for f in findings[:5]
        )
        report = (
            f"## Sovereign Supply-Chain Risk Brief — {state.get('bom_name')}\n\n"
            f"**Overall Risk:** {state.get('overall_risk_score')}/100 ({state.get('risk_tier')}) | "
            f"**Total BOM Mass:** {state.get('total_mass_kg')} kg\n\n"
            f"### Top Mineral Chokepoints\n{top_lines}\n\n"
            f"*Set `GEMINI_API_KEY` in `.env` to enable full Gemini executive synthesis.*"
        )
        mode = "deterministic_fallback"
    else:
        llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL)
        context_block = "\n\n---\n\n".join(
            f"[{p['title']}]\n{p['content']}" for p in passages
        )
        prompt = f"""You are AstraMet-AI, an aerospace metallurgy & sovereign supply-chain strategist for India.
Write a concise, executive-ready Markdown risk & mitigation brief for the BOM below.
Ground every claim strictly in the provided stoichiometric metrics, risk scores, and retrieved knowledge-base passages. Do not invent citations or numbers.

BOM Name: {state.get('bom_name')}
Total Mass: {state.get('total_mass_kg')} kg
Overall Sovereign Risk: {state.get('overall_risk_score')}/100 ({state.get('risk_tier')})
Unmatched Alloys: {state.get('unmatched_alloys')}

Critical Mineral Findings (JSON):
{json.dumps(findings, indent=2)}

Retrieved India Sovereign Corridor Passages:
{context_block}

Output Structure:
1. **Executive Verdict** (2-3 sentences: primary vulnerability and urgency)
2. **Top Chokepoints** (bullet list of the 3-4 highest-risk elements with exact kg, risk score, export-control status, and bottleneck)
3. **India Sovereign Mitigation Playbook** (concrete sourcing/corridor actions tied directly to the retrieved passages)
4. **30-90 Day Engineering & Procurement Actions** (3 crisp numbered actions)
"""
        response = llm.invoke(prompt)
        if isinstance(response.content, str):
            report = response.content
        elif isinstance(response.content, list):
            report = "\n".join(
                b.get("text", "") for b in response.content
                if isinstance(b, dict) and b.get("type") == "text"
            )
        else:
            report = str(response.content)
        mode = GEMINI_MODEL

    trace = list(state.get("agent_trace", []))
    trace.append(f"Agent 4 (Report Generator): Synthesized executive brief via {mode}.")

    return {
        "executive_report": report,
        "agent_trace": trace,
    }


def build_graph():
    builder = StateGraph(AstraMetState)
    builder.add_node("stoichiometry", stoichiometry_agent)
    builder.add_node("risk_scoring", risk_scoring_agent)
    builder.add_node("corridor_rag", corridor_rag_agent)
    builder.add_node("report_generator", report_generator_agent)

    builder.add_edge(START, "stoichiometry")
    builder.add_edge("stoichiometry", "risk_scoring")
    builder.add_edge("risk_scoring", "corridor_rag")
    builder.add_edge("corridor_rag", "report_generator")
    builder.add_edge("report_generator", END)
    return builder.compile()


astramet_graph = build_graph()


def run_bom_analysis(bom_name: str, bom_csv_text: str) -> AstraMetState:
    return astramet_graph.invoke({
        "bom_name": bom_name,
        "bom_csv_text": bom_csv_text,
        "agent_trace": [],
    })


if __name__ == "__main__":
    sample_file = ROOT_DIR / "data" / "sample_boms" / "aero_turbine_blade.csv"
    result = run_bom_analysis(sample_file.stem, sample_file.read_text(encoding="utf-8"))
    print("\n=== AGENT TRACE ===")
    for line in result["agent_trace"]:
        print(" -", line)
    print(f"\nOverall Risk: {result['overall_risk_score']}/100 ({result['risk_tier']})")
    print("\n=== EXECUTIVE REPORT ===\n")
    print(result["executive_report"])
