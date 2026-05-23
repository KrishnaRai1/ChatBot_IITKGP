from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Optional
import time

from rag_db_bridge import ask, find_matching_collections

# ─── App ──────────────────────────────────────────────────────────────────────

app = FastAPI(
    title       = "University Regulations RAG API",
    description = "FastAPI backend for the university regulations QnA chatbot.",
    version     = "1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)

# ─── Degree options ───────────────────────────────────────────────────────────

VALID_DEGREES = ["UG", "PG", "PhD", "M.Tech", "MBA", "MCP", "MDM", "Other"]

# Global counter for conversations (increments on every frontend refresh/load)
SESSION_COUNTER = 0

# ─── Schemas ──────────────────────────────────────────────────────────────────

class DegreesResponse(BaseModel):
    degrees: List[str]
    config_id: str


class SourceItem(BaseModel):
    collection    : str
    date          : str
    weight        : float
    raw_score     : float
    weighted_score: float
    text          : str


class HistoryItem(BaseModel):
    role   : str   # "user" or "assistant"
    content: str


class QueryRequest(BaseModel):
    degree   : str             = Field(..., example="UG")
    question : str             = Field(..., example="What is the minimum attendance requirement?")
    history  : List[HistoryItem] = Field(default=[], description="Previous turns in the conversation")
    config_id: str             = Field(default="default", description="Conversation configuration ID")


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
    return {"status": "ok", "message": "RAG backend is running."}


@app.get("/degrees", response_model=DegreesResponse, tags=["Config"])
def get_degrees():
    global SESSION_COUNTER
    SESSION_COUNTER += 1
    new_config_id = str(SESSION_COUNTER)
    return {
        "degrees": VALID_DEGREES,
        "config_id": new_config_id
    }


@app.get("/degrees/{degree}/collections", tags=["Config"])
def get_collections_for_degree(degree: str):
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
    Main RAG endpoint with in-chat memory.
    Frontend must pass the full conversation history on each request.
    The backend is stateless — history lives on the frontend side.
    """
    if body.degree not in VALID_DEGREES:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid degree '{body.degree}'. Valid options: {VALID_DEGREES}"
        )

    if not body.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    collections = find_matching_collections(body.degree)
    if not collections:
        raise HTTPException(
            status_code=404,
            detail=f"No documents found for degree '{body.degree}'. Please ingest relevant PDFs first."
        )

    # Convert history pydantic models to plain dicts for rag_bridge
    history = [{"role": h.role, "content": h.content} for h in body.history]

    start      = time.perf_counter()
    answer, sources = ask(body.degree, body.question, history, body.config_id)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

    return QueryResponse(
        degree            = body.degree,
        question          = body.question,
        answer            = answer,
        sources           = [SourceItem(**s) for s in sources],
        collections_found = len(collections),
        latency_ms        = elapsed_ms,
    )