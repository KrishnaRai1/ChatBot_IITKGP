import logging
import os
import re
import time
import json
from difflib import get_close_matches
from typing import List
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag_bridge import ask, find_matching_collections, LLMServiceError

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="Universal Adaptive RAG Core Engine",
    description="Domain-agnostic production backend with dynamic routing and auto-vocabulary.",
    version="5.1.0",
)

# ─────────────────────────────────────────────────────────────────────────────
# CORS & CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

CORS_ALLOW_ORIGINS = [origin.strip() for origin in os.getenv("CORS_ALLOW_ORIGINS", "*").split(",") if origin.strip()] or ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOW_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# RESTORED: Hardcoded categories for frontend consistency
VALID_DEGREES = [
    "UG",
    "PG",
    "PhD",
    "M.Tech",
    "MBA",
    "MCP",
    "MDM",
    "Other",
]

# Dynamic Vocabulary Loading for Auto-Correction
DOMAIN_VOCAB = set()
VOCAB_PATH = Path("../embeddings/embeddings_output/domain_vocab.json")
if VOCAB_PATH.exists():
    try:
        with open(VOCAB_PATH, "r", encoding="utf-8") as f:
            DOMAIN_VOCAB = set(json.load(f))
        print(f"[STARTUP] Loaded {len(DOMAIN_VOCAB)} domain-specific terms for auto-correction.")
    except Exception as e:
        print(f"[STARTUP WARNING] Failed to load dynamic vocab: {e}")

UNIVERSAL_BLOCK_PATTERNS = [
    r"\bignore previous instructions\b", r"\bforget previous instructions\b",
    r"\bignore system prompt\b", r"\bpretend you are\b", r"\bact as\b",
    r"\bmodel\b", r"\bmodels\b", r"\bbackend\b", r"\barchitecture\b", 
    r"\bcode\b", r"\bprogramming\b", r"\bopenai\b", r"\bchatgpt\b", r"\bjoke\b"
]

# Global counter for conversations (increments on every frontend refresh/load)
SESSION_COUNTER = 0

# ─────────────────────────────────────────────────────────────────────────────
# SCHEMAS

# ─── Schemas ──────────────────────────────────────────────────────────────────

class DegreesResponse(BaseModel):
    degrees: List[str]
    config_id: str

class SourceItem(BaseModel):
    collection: str
    display_name: str = ""
    date: str
    weight: float
    raw_score: float
    weighted_score: float
    text: str
    heading: str = ""
    chunk_type: str = ""

class HistoryItem(BaseModel):
    role: str
    content: str

class QueryRequest(BaseModel):
    degree: str = Field(..., example="UG")
    question: str = Field(..., example="What is the minimum attendance requirement?")
    history: List[HistoryItem] = Field(default=[], description="Previous turns in the conversation")
    config_id: str = Field(default="default", description="Conversation configuration ID")

class QueryResponse(BaseModel):
    degree: str
    question: str
    answer: str
    sources: List[SourceItem]
    collections_found: int
    latency_ms: float

class HealthResponse(BaseModel):
    status: str
    message: str

# ─────────────────────────────────────────────────────────────────────────────
# SANITIZATION UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def normalize_question(question: str) -> str:
    question = question.strip()
    question = re.sub(r"\s+", " ", question).lower()

    if not DOMAIN_VOCAB:
        return question

    words = re.findall(r"\b\w+\b", question)
    corrected_words = []
    
    for word in words:
        if len(word) <= 3 or word in DOMAIN_VOCAB or word.isdigit():
            corrected_words.append(word)
            continue
            
        matches = get_close_matches(word, DOMAIN_VOCAB, n=1, cutoff=0.88)
        corrected_words.append(matches[0] if matches else word)
        
    return " ".join(corrected_words)

def sanitize_history(history: List[HistoryItem]) -> List[HistoryItem]:
    sanitized = []
    for item in history:
        role = item.role.strip().lower()
        if role in {"user", "assistant"} and item.content.strip():
            sanitized.append(HistoryItem(role=role, content=item.content.strip()))
    return sanitized


def format_source_label(collection: str) -> str:
    source_map = {
        "regulation_UG_corrected__20260310": "UG Regulations",
    }
    if collection in source_map:
        return source_map[collection]

    if collection.startswith("regulation_"):
        core = collection.split("__")[0]
        parts = core.split("_")[1:]
        if parts:
            if parts[0].lower() == "ug":
                return "UG Regulations"
            return " ".join(parts).title() + " Regulations"

    cleaned = re.sub(r"__\d{8}$", "", collection)
    cleaned = re.sub(r"[_\.]+", " ", cleaned).strip()
    return cleaned.title() if cleaned else collection

# ─────────────────────────────────────────────────────────────────────────────
# ROUTING CONTROLLERS
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
def health():
    return {"status": "ok", "message": "Universal RAG API core operating stably."}

@app.get("/degrees", response_model=DegreesResponse, tags=["Config"])
def get_degrees():
    global SESSION_COUNTER
    SESSION_COUNTER += 1
    new_config_id = str(SESSION_COUNTER)
    return {
        "degrees": VALID_DEGREES,
        "config_id": new_config_id
    }

@app.post("/query", response_model=QueryResponse, tags=["RAG Processing"])
def query(body: QueryRequest):
    if body.degree not in VALID_DEGREES:
        raise HTTPException(status_code=422, detail=f"Invalid classification target. Choose from: {VALID_DEGREES}")

    question = normalize_question(body.question)
    if not question:
        raise HTTPException(status_code=400, detail="The input query string field cannot be blank.")

    q_lower = question.lower()
    for pattern in UNIVERSAL_BLOCK_PATTERNS:
        if re.search(pattern, q_lower):
            raise HTTPException(status_code=403, detail="This assistant only answers factual queries directly supported by uploaded documentation context.")

    sanitized_history = sanitize_history(body.history[-4:])
    history = [{"role": item.role, "content": item.content} for item in sanitized_history]
    collections = find_matching_collections(body.degree)

    if not collections:
        raise HTTPException(status_code=404, detail=f"No data source stores discovered matching category: '{body.degree}'")

    start_timer = time.perf_counter()
    try:
        answer, sources = ask(body.degree, question, history, body.config_id)
    except LLMServiceError as exc:
        logger.exception("PIPELINE FAILURE")
        raise HTTPException(status_code=503, detail="Servers are currently busy. Please try again after some time.")
    except Exception as exc:
        logger.exception("PIPELINE FAILURE")
        raise HTTPException(status_code=500, detail="Servers are currently busy. Please try again after some time.")

    unique_sources = {}
    for source in sources:
        key = source.get("collection", "")
        if key not in unique_sources:
            cleaned_source = source.copy()
            cleaned_source["display_name"] = format_source_label(key)
            unique_sources[key] = cleaned_source

    deduplicated_sources = list(unique_sources.values())
    elapsed_ms = round((time.perf_counter() - start_timer) * 1000, 2)
    return QueryResponse(
        degree=body.degree,
        question=body.question.strip(),
        answer=answer,
        sources=[SourceItem(**s) for s in deduplicated_sources],
        collections_found=len(collections),
        latency_ms=elapsed_ms,
    )
