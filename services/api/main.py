from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from services.worker.graph import run_bom_analysis  # noqa: E402

SAMPLE_BOMS_DIR = ROOT_DIR / "data" / "sample_boms"
FRONTEND_INDEX = ROOT_DIR / "frontend" / "index.html"
MAX_UPLOAD_BYTES = 1_000_000

app = FastAPI(
    title="AstraMet-AI Sovereign Supply-Chain Engine",
    version="0.2.1",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def serve_frontend():
    if FRONTEND_INDEX.exists():
        return FileResponse(FRONTEND_INDEX)
    return {"service": "AstraMet-AI API", "docs": "/docs"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "gemini_configured": bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")),
        "gemini_model": os.getenv("GEMINI_MODEL", "gemini-4-hydrogen"),
        "database_configured": bool(os.getenv("DATABASE_URL")),
        "sample_boms": sorted(p.stem for p in SAMPLE_BOMS_DIR.glob("*.csv")),
    }


@app.get("/api/boms")
def list_sample_boms():
    return {
        "boms": [
            {"id": p.stem, "filename": p.name}
            for p in sorted(SAMPLE_BOMS_DIR.glob("*.csv"))
        ]
    }


@app.post("/api/analyze/sample/{bom_id}")
def analyze_sample_bom(bom_id: str):
    bom_path = SAMPLE_BOMS_DIR / f"{bom_id}.csv"
    if not bom_path.exists():
        raise HTTPException(status_code=404, detail=f"Sample BOM '{bom_id}' not found.")
    result = run_bom_analysis(bom_id, bom_path.read_text(encoding="utf-8"))
    result.pop("bom_csv_text", None)
    return result


@app.post("/api/analyze/upload")
async def analyze_uploaded_bom(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv BOM file.")
    raw = await file.read()
    if not raw.strip():
        raise HTTPException(status_code=400, detail="Uploaded CSV is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="CSV too large (max 1 MB).")
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="Uploaded CSV must be valid UTF-8.")
    result = run_bom_analysis(Path(file.filename).stem, content)
    result.pop("bom_csv_text", None)
    return result
