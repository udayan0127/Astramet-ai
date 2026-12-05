import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import redis

load_dotenv()

app = FastAPI(
    title="AstraMet AI Gateway",
    description="Critical Mineral & Aerospace Alloy Supply-Chain Risk API",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/astramet")
cache_client = redis.from_url(REDIS_URL, decode_responses=True)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "service": "astramet-api",
        "environment": os.getenv("ENVIRONMENT", "development"),
    }
