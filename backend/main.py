from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import time

from rag_bridge import ask, find_matching_collections

# ─── App ──────────────────────────────────────────────────────────────────────

app = FastAPI(
    title       = "University Regulations RAG API",
    description = "FastAPI backend for the university regulations QnA chatbot.",
    version     = "1.0.0",
)

# Allow frontend dev server (adjust origins in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],   # tighten this to your frontend URL in prod
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)

# ─── Degree options (single source of truth) ──────────────────────────────────

VALID_DEGREES = ["UG", "PG", "PhD", "M.Tech", "MBA", "MCP", "MDM", "Other"]

# ─── Schemas ──────────────────────────────────────────────────────────────────

class DegreesResponse(BaseModel):
    degrees: List[str]


class SourceItem(BaseModel):
    collection    : str
    date          : str
    weight        : float
    raw_score     : float
    weighted_score: float
    text          : str


class QueryRequest(BaseModel):
    degree  : str = Field(..., example="UG",
                          description="Degree program selected by user")
    question: str = Field(..., example="What is the minimum attendance requirement?")


class QueryResponse(BaseModel):
    degree           : str
    question         : str
    answer           : str
    sources          : List[SourceItem]
    collections_found: int
    latency_ms       : float


class HealthResponse(BaseModel):
    status : str
    message: str

# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health():
    """Simple health check for the frontend to ping on load."""
    return {"status": "ok", "message": "RAG backend is running."}


@app.get("/degrees", response_model=DegreesResponse, tags=["Config"])
def get_degrees():
    """
    Returns the list of available degree options.
    Frontend uses this to populate the degree selector on first load.
    """
    return {"degrees": VALID_DEGREES}


@app.get("/degrees/{degree}/collections", tags=["Config"])
def get_collections_for_degree(degree: str):
    """
    Returns which ChromaDB collections are available for a given degree.
    Frontend can use this to warn the user if no documents are loaded yet.
    """
    if degree not in VALID_DEGREES:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid degree '{degree}'. Valid options: {VALID_DEGREES}"
        )

    collections = find_matching_collections(degree)
    return {
        "degree"     : degree,
        "count"      : len(collections),
        "collections": [
            {"name": c["name"], "date": c["date"].strftime("%Y-%m-%d"), "weight": c["weight"]}
            for c in collections
        ],
        "available"  : len(collections) > 0,
    }


@app.post("/query", response_model=QueryResponse, tags=["RAG"])
def query(body: QueryRequest):
    """
    Main RAG endpoint.
    Receives degree + question from the frontend chat panel,
    runs the full RAG pipeline, and returns the answer with sources.
    """
    if body.degree not in VALID_DEGREES:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid degree '{body.degree}'. Valid options: {VALID_DEGREES}"
        )

    if not body.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    # Check collections exist before running pipeline
    collections = find_matching_collections(body.degree)
    if not collections:
        raise HTTPException(
            status_code=404,
            detail=f"No documents found for degree '{body.degree}'. Please ingest relevant PDFs first."
        )

    # Run RAG pipeline
    start  = time.perf_counter()
    answer, sources = ask(body.degree, body.question)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

    return QueryResponse(
        degree            = body.degree,
        question          = body.question,
        answer            = answer,
        sources           = [SourceItem(**s) for s in sources],
        collections_found = len(collections),
        latency_ms        = elapsed_ms,
    )