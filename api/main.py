"""
SHL Assessment Recommendation API
Endpoints: GET /health  |  POST /recommend
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import List, Optional
import requests as req
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from api.recommender import get_recommender

app = FastAPI(
    title="SHL Assessment Recommendation API",
    description="AI-powered SHL assessment recommendations via RAG pipeline",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND = Path(__file__).parent.parent / "frontend"


# ── Models ────────────────────────────────────────────────────────────────────

class RecommendRequest(BaseModel):
    query: str = Field(..., description="Natural language query, job description text, or URL")
    top_k: Optional[int] = Field(10, ge=1, le=10)


class Assessment(BaseModel):
    url: str
    adaptive_support: str
    description: str
    duration: int
    remote_testing: str
    test_type: List[str]


class RecommendResponse(BaseModel):
    recommended_assessments: List[Assessment]


# ── Helpers ───────────────────────────────────────────────────────────────────

def fetch_url(url: str) -> str:
    try:
        from bs4 import BeautifulSoup
        r = req.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, 'html.parser')
        for t in soup(['script', 'style', 'nav', 'footer']):
            t.decompose()
        return soup.get_text(' ', strip=True)[:5000]
    except Exception as e:
        raise HTTPException(422, f"Could not fetch URL: {e}")


def fmt(a: dict) -> Assessment:
    return Assessment(
        url=a.get('url', ''),
        adaptive_support="Yes" if a.get('adaptive_support') else "No",
        description=str(a.get('description', ''))[:300],
        duration=int(a.get('duration') or 0),
        remote_testing="Yes" if a.get('remote_testing') else "No",
        test_type=a.get('test_types', [])
    )


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "healthy", "message": "SHL Assessment Recommendation API is running"}


@app.post("/recommend", response_model=RecommendResponse)
def recommend(body: RecommendRequest):
    query = body.query.strip()
    if not query:
        raise HTTPException(400, "Query cannot be empty")

    if query.startswith(("http://", "https://")):
        query = fetch_url(query)

    if len(query) < 5:
        raise HTTPException(400, "Query too short")

    try:
        rec = get_recommender()
        results = rec.recommend(query, top_k=body.top_k)
        return RecommendResponse(recommended_assessments=[fmt(r) for r in results])
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    except Exception as e:
        raise HTTPException(500, f"Internal error: {e}")


# ── Serve frontend ────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return FileResponse(str(FRONTEND / "index.html"))


if FRONTEND.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND)), name="static")
