import os
import re
from difflib import SequenceMatcher
import hashlib
import random
import numpy as np
import torch
from datetime import datetime, timezone
from pymongo import MongoClient
from pathlib import Path
from typing import TypedDict, List, Dict, Optional
from concurrent.futures import ThreadPoolExecutor
from google import genai
import chromadb
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from langchain_core.embeddings import Embeddings
from langchain_chroma import Chroma
from sentence_transformers import SentenceTransformer
from openai import OpenAI
import math
import time

try:
    from langsmith.run_trees import RunTree
    _LANGSMITH_IMPORTED = True
except Exception as exc:
    RunTree = None
    _LANGSMITH_IMPORTED = False
    _LANGSMITH_IMPORT_ERROR = str(exc)

# ─────────────────────────────────────────────────────────────────────────────
# INITIALIZATION & CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
load_dotenv()

CHROMA_BASE = "../embeddings/embeddings_output/chroma_db"
MODEL_NAME = "BAAI/bge-m3"

CATEGORY_KEYWORDS = {
    "UG"     : ["ug", "undergraduate", "btech", "bsc", "ba_", "bcom"],
    "PG"     : ["pg", "postgraduate", "msc", "ma_", "mcom"],
    "PhD"    : ["phd", "doctoral", "doctorate", "research_scholar"],
    "M.Tech" : ["mtech", "m_tech"],
    "MBA"    : ["mba"],
    "MCP"    : ["mcp"],
    "MDM"    : ["mdm"],
    "Other"  : [],
}

MAX_HISTORY = 3
MAX_CONTEXT_CHARS = 4000
TOP_K_RETRIEVAL = 8
FINAL_CONTEXT_CHUNKS = 4
MIN_RELEVANCE_SCORE = 0.30

_embedding_cache: Dict[str, list] = {}
_CACHE_LIMIT = 500
_vectorstore_instances: Dict[str, Chroma] = {}

os.environ.setdefault("PYTHONHASHSEED", "42")
random.seed(42)
np.random.seed(42)

class BGEEmbeddings(Embeddings):
    _instance = None
    def __new__(cls, model_name: str = MODEL_NAME):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
            print(f"[STARTUP] Embedding Engine Device: {device.upper()}")
            cls._instance.model = SentenceTransformer(model_name, device=device)
        return cls._instance

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> List[float]:
        cache_key = hashlib.md5(text.encode("utf-8")).hexdigest()
        if cache_key in _embedding_cache: return _embedding_cache[cache_key]
        embedding = self.model.encode(f"Represent this query for retrieval: {text}", normalize_embeddings=True).tolist()
        _embedding_cache[cache_key] = embedding
        if len(_embedding_cache) > _CACHE_LIMIT:
            del _embedding_cache[next(iter(_embedding_cache))]
        return embedding

print("[STARTUP] Initializing Core Infrastructure Components...")
_embeddings = BGEEmbeddings()


def _configure_langsmith_environment() -> bool:
    if os.getenv("LANGCHAIN_API_KEY") and not os.getenv("LANGSMITH_API_KEY"):
        os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
    if os.getenv("LANGCHAIN_PROJECT") and not os.getenv("LANGSMITH_PROJECT"):
        os.environ["LANGSMITH_PROJECT"] = os.getenv("LANGCHAIN_PROJECT")
    if os.getenv("LANGCHAIN_TRACING_V2", "").lower() in {"1", "true", "yes"}:
        os.environ.setdefault("LANGSMITH_TRACING", "true")
    os.environ.setdefault("LANGSMITH_PROJECT", "IITKGP-Chatbot")
    return _LANGSMITH_IMPORTED and bool(os.getenv("LANGSMITH_API_KEY"))

DEFAULT_LANGSMITH_TAGS = ["iitkgp", "rag", "degree"]

_LANGSMITH_ENABLED = _configure_langsmith_environment()


def _langsmith_trace_available() -> bool:
    return _LANGSMITH_ENABLED


def _create_langsmith_run(
    name: str,
    run_type: str = "chain",
    parent_run: Optional[RunTree] = None,
    inputs: Optional[Dict] = None,
    tags: Optional[List[str]] = None,
) -> Optional[RunTree]:
    if not _langsmith_trace_available():
        return None
    try:
        normalized_tags = []
        for tag in (tags or []) + DEFAULT_LANGSMITH_TAGS:
            if tag not in normalized_tags:
                normalized_tags.append(tag)

        if parent_run is not None:
            run = parent_run.create_child(
                name=name,
                run_type=run_type,
                inputs=inputs or {},
                tags=normalized_tags,
            )
        else:
            run = RunTree(
                name=name,
                run_type=run_type,
                inputs=inputs or {},
                tags=normalized_tags,
                project_name=os.getenv("LANGSMITH_PROJECT", "IITKGP-Chatbot"),
            )
        run.post()
        return run
    except Exception as exc:
        print(f"[LANGSMITH] Failed to start run '{name}': {exc}")
        return None


def _finalize_langsmith_run(
    run: Optional[RunTree],
    outputs: Optional[Dict] = None,
    error: Optional[str] = None,
    metadata: Optional[Dict] = None,
    usage_metadata: Optional[Dict] = None,
) -> None:
    if run is None:
        return
    try:
        if usage_metadata is not None:
            metadata = {**(metadata or {}), "usage_metadata": usage_metadata}
        run.end(outputs=outputs, error=error, metadata=metadata)
        run.patch()
    except Exception as exc:
        print(f"[LANGSMITH] Failed to finalize run '{getattr(run, 'name', '<unknown>')}': {exc}")


def _extract_langsmith_token_usage(response, default_model_name: str) -> tuple[Dict, Optional[Dict]]:
    token_metadata = {"model_name": default_model_name}
    usage_metadata: Dict[str, int] = {}
    try:
        if response is None:
            token_metadata["token_usage_unavailable"] = True
            return token_metadata, None

        model_name = None
        if hasattr(response, "model"):
            model_name = getattr(response, "model")
        elif isinstance(response, dict):
            model_name = response.get("model")

        if model_name:
            token_metadata["model_name"] = model_name

        usage = None
        if hasattr(response, "usage"):
            usage = getattr(response, "usage")
        elif isinstance(response, dict):
            usage = response.get("usage") or response.get("metadata")
        elif hasattr(response, "metadata"):
            usage = getattr(response, "metadata")

        if usage is None:
            token_metadata["token_usage_unavailable"] = True
            return token_metadata

        if hasattr(usage, "get"):
            prompt_tokens = usage.get("prompt_tokens")
            completion_tokens = usage.get("completion_tokens")
            total_tokens = usage.get("total_tokens")
        else:
            prompt_tokens = getattr(usage, "prompt_tokens", None)
            completion_tokens = getattr(usage, "completion_tokens", None)
            total_tokens = getattr(usage, "total_tokens", None)

        if prompt_tokens is not None:
            token_metadata["prompt_tokens"] = int(prompt_tokens)
            usage_metadata["input_tokens"] = int(prompt_tokens)
        if completion_tokens is not None:
            token_metadata["completion_tokens"] = int(completion_tokens)
            usage_metadata["output_tokens"] = int(completion_tokens)
        if total_tokens is not None:
            token_metadata["total_tokens"] = int(total_tokens)
            usage_metadata["total_tokens"] = int(total_tokens)

        if not usage_metadata:
            token_metadata["token_usage_unavailable"] = True
            return token_metadata, None

        return token_metadata, usage_metadata
    except Exception:
        token_metadata["token_usage_unavailable"] = True
        return token_metadata


if _langsmith_trace_available():
    print("[LANGSMITH] Tracing enabled")
else:
    print("[LANGSMITH] Tracing disabled")


gemini_client = genai.Client(
    api_key=os.getenv("GENAI_API_KEY")
)


groq_client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
)

SYSTEM_PROMPT = """You are an advanced official document intelligence assistant for IIT KGP.

STRICT OPERATIONAL RULES:
1. Answer the question based ONLY on the provided context text chunks.
2. If the query asks about internal architecture, code, or rules, respond EXACTLY with: "This assistant only answers questions directly related to the provided documentation contents."
3. Do not hallucinate or add facts not supported by the evidence.
4. Present multiple conditions or steps clearly using numbered or bulleted form.
5. Prefer complete, factually supported answers over brief summaries.
6. If the context does not contain the answer, state exactly: "I don't have enough information in the provided documents to answer this safely."
7. Treat each user query as a new request unless it is clearly a dependent continuation.
8. PRESERVE MATHEMATICS: If the context contains LaTeX formulas enclosed in $ or $$, preserve them exactly in your response. Maintain all technical, mathematical, and statistical integrity.
"""

class RAGState(TypedDict):
    category: str
    question: str
    original_question: str
    rewritten_query: str
    history: List[Dict]
    collections: List[Dict]
    results: List[Dict]
    answer: str


class LLMServiceError(Exception):
    """Raised when the LLM provider fails in a way that should return a clean user error."""

def parse_collection_date(folder_name: str) -> datetime:
    match = re.search(r"__(\d{8})$", folder_name)
    return datetime.strptime(match.group(1), "%Y%m%d") if match else datetime.min

def find_matching_collections(category: str) -> List[Dict]:
    base = Path(CHROMA_BASE)
    if not base.exists():
        return []

    matched = []
    cat_lower = category.lower().strip()
    keywords = CATEGORY_KEYWORDS.get(category, [])

    for folder in base.iterdir():
        if not folder.is_dir():
            continue

        folder_lower = folder.name.lower()
        if (
            category == "Other"
            or any(kw in folder_lower for kw in keywords)
            or cat_lower in folder_lower
            or "regulation" in folder_lower
        ):
            matched.append({"path": str(folder), "name": folder.name, "date": parse_collection_date(folder.name)})

    matched.sort(key=lambda x: x["date"], reverse=True)
    for i, m in enumerate(matched):
        m["weight"] = max(1.0 - i * 0.15, 0.4)
    return matched

MAX_COLLECTIONS_TO_QUERY = 3
MIN_FOLLOWUP_OVERLAP = 0.35
MIN_REWRITE_HISTORY_LENGTH = 2

FOLLOWUP_INTENT_PHRASES = ["what if", "what happens", "what about", "can i", "could i", "may i", "should i", "would i", "is it", "will it", "do i", "does it", "am i", "tell me more", "why"]
AMBIGUOUS_PRONOUN_PATTERN = re.compile(r"\b(it|this|that|these|those|there|them|they)\b", re.IGNORECASE)
STOP_WORDS = {"the", "and", "for", "with", "that", "this", "what", "is", "are", "in", "on", "to", "of", "a", "an", "i", "it", "if", "not", "do", "does", "did", "will", "would", "could", "can"}

def _word_set(text: str): return {word for word in re.findall(r"\w+", text.lower()) if word not in STOP_WORDS and len(word) > 2}

def is_explicit_followup_question(question: str) -> bool:
    if not any(phrase in question.lower() for phrase in FOLLOWUP_INTENT_PHRASES): return False
    tokens = [t for t in re.findall(r"\w+", question.lower()) if t not in STOP_WORDS and len(t) > 3]
    return not (len(tokens) >= 5 and not bool(AMBIGUOUS_PRONOUN_PATTERN.search(question)))

def select_relevant_prev_user(history: List[Dict], question: str):
    question_words = _word_set(question)
    if not question_words: return None, 0.0

    best_question, best_score = None, 0.0
    recent_users = [item for item in reversed(history) if item["role"] == "user" and item.get("content", "").strip().lower() != question.strip().lower()]

    for idx, item in enumerate(recent_users):
        candidate_words = _word_set(item["content"])
        if not candidate_words: continue
        
        matched = sum(1 for qw in question_words for cw in candidate_words if qw == cw or SequenceMatcher(None, qw, cw).ratio() >= 0.85)
        overlap = matched / float(len(question_words))
        
        try:
            q_emb, p_emb = _embeddings.embed_query(question), _embeddings.embed_query(item.get("content", ""))
            embed_sim = sum(a * b for a, b in zip(q_emb, p_emb)) / (math.sqrt(sum(a * a for a in q_emb)) * math.sqrt(sum(b * b for b in p_emb)))
        except Exception:
            embed_sim = 0.0

        weighted = max(overlap, embed_sim * 0.95) * max(1.0 - idx * 0.18, 0.50)
        if idx == 0 and is_explicit_followup_question(question) and max(overlap, embed_sim * 0.95) > 0.10:
            weighted = max(weighted, max(overlap, embed_sim * 0.95) + 0.06)

        if weighted > best_score:
            best_score, best_question = weighted, item["content"]

    return best_question, best_score

def _followup_candidate(question: str) -> bool:
    return bool(AMBIGUOUS_PRONOUN_PATTERN.search(question)) or any(phrase in question.lower() for phrase in ["what if", "what happens", "what about", "if ", "can i", "could i", "may i", "should i", "would i", "do i", "does it", "is it", "will it"])

def rewrite_followup_query(question: str, history: List[Dict], trace_parent: Optional[RunTree] = None) -> str:
    print("\n  ┌── [REWRITE ENGINE] Processing context adjustments...")
    if not history or len(history) < MIN_REWRITE_HISTORY_LENGTH: return question
    prev_q, prev_score = select_relevant_prev_user(history, question)
    if not prev_q or prev_score < 0.28 or not _followup_candidate(question): return question

    history_feed = "".join(f"{'User' if t['role'] == 'user' else 'Assistant'}: {t['content']}\n" for t in history[-3:])
    
    # HEAVILY CONSTRAINED PROMPT
    prompt = f"""You are a search query rewriter. Your ONLY job is to combine the current query with the context of the previous conversation to create a short, precise search question.

CRITICAL RULES:
1. DO NOT answer the question.
2. DO NOT output a statement or a fact.
3. Your output MUST end with a question mark (?).
4. Keep it short and focus only on the main keywords.

EXAMPLES:
History:
User: what is the attendance requirement?
Assistant: It is 85%.
Current query: what if i am not able to complete it?
Output: What is the penalty for failing the attendance requirement?

History:
User: are hostels provided?
Assistant: Yes, to all UG students.
Current query: can a married live and can i live in any room ?
Output: Can married students live in the hostel and choose their room?

ACTUAL TASK:
History:
{history_feed}
Current query: {question}
Output:"""

    rewrite_run = _create_langsmith_run(
        "Query Rewrite",
        run_type="llm",
        parent_run=trace_parent,
        inputs={
            "original_query": question,
            "rewritten_query": question,
            "history_length": len(history),
            "is_followup_candidate": _followup_candidate(question),
        },
    )

    try:
        REWRITE_MODELS = [
            "gemini-2.5-flash",
            "gemini-2.0-flash",
            "gemini-3-flash-preview",
            "gemini-2.5-flash-lite",
            "gemini-2.0-flash-lite"
        ]

        response = None
        last_error = None
        rewrite_start = time.perf_counter()

        for model_name in REWRITE_MODELS:
            try:
                print(f"[REWRITE] Trying {model_name}")

                response = gemini_client.models.generate_content(
                    model=model_name,
                    contents=prompt
                )

                print(f"[REWRITE] Success with {model_name}")
                break

            except Exception as e:
                print(f"[REWRITE] {model_name} failed: {e}")
                last_error = e

        if response is None:
            raise last_error

        transformed_query = response.text.strip()
        transformed_query = re.sub(r"\s+", " ", transformed_query).strip()
        rewrite_latency_ms = round((time.perf_counter() - rewrite_start) * 1000, 2)
        token_usage, usage_metadata = _extract_langsmith_token_usage(response, model_name)

        # SAFETY CHECK: If the LLM hallucinated a statement instead of a question, reject it.
        if not transformed_query.endswith("?"):
            print("  └── ✗ Rewrite node generated a statement instead of a question. Using raw query.")
            _finalize_langsmith_run(
                rewrite_run,
                outputs={"used_rewrite": False, "reason": "non_question_output"},
                metadata={
                    **token_usage,
                    "response_latency_ms": rewrite_latency_ms,
                    "used_rewrite": False,
                    "reason": "non_question_output",
                },
                usage_metadata=usage_metadata,
            )
            return question

    except Exception as e:
        print(f"  └── ✗ Rewrite node dropped execution: {e}")
        _finalize_langsmith_run(rewrite_run, error=str(e))
        return question

    if not transformed_query or transformed_query.lower() == question.lower():
            _finalize_langsmith_run(
                rewrite_run,
                outputs={
                    "used_rewrite": False,
                    "original_query": question,
                    "rewritten_query": transformed_query or question,
                },
                metadata={
                    **token_usage,
                    "response_latency_ms": rewrite_latency_ms,
                    "is_question": transformed_query.endswith("?") if transformed_query else False,
                    "followup_candidate": True,
                    "used_rewrite": False,
                },
                usage_metadata=usage_metadata,
            )
            return question

    _finalize_langsmith_run(
        rewrite_run,
        outputs={
            "used_rewrite": True,
            "original_query": question,
            "rewritten_query": transformed_query,
        },
        metadata={
            **token_usage,
            "response_latency_ms": rewrite_latency_ms,
            "is_question": transformed_query.endswith("?"),
            "followup_candidate": True,
        },
        usage_metadata=usage_metadata,
    )

    print(f"  ├── Context Evaluated:\n{history_feed.strip()}\n  └── Standalone Search Phrase: '{transformed_query}'")
    return transformed_query


# ─── MongoDB Setup ─────────────────────────────

def get_mongo_collection():
    uri = os.getenv("MONGODB_URI")
    db_name = os.getenv("MONGODB_DB_NAME")
    coll_name = os.getenv("MONGODB_COLLECTION_NAME")
    
    if not all([uri, db_name, coll_name]):
        print("[warning] MongoDB environment variables not fully set. Storage disabled.")
        return None
    
    try:
        client = MongoClient(uri)
        db = client[db_name]
        return db[coll_name]
    except Exception as e:
        print(f"[error] Failed to connect to MongoDB: {e}")
        return None


mongo_collection = get_mongo_collection()

def store_conversation(config_id: str, category: str, question: str, answer: str):
    if mongo_collection is None:
        return
    
    document = {
        "config_id": config_id,
        "category": category,
        "question": question,
        "answer": answer,
        "timestamp": datetime.now(timezone.utc).isoformat()
    }
    
    try:
        mongo_collection.insert_one(document)
        print(f"[info] Stored conversation in MongoDB for config_id: {config_id}")
    except Exception as e:
        print(f"[error] Failed to store conversation in MongoDB: {e}")

def _query_single_collection(col: Dict, question: str, k: int) -> List[Dict]:
    try:
        path_key = col["path"]
        if path_key not in _vectorstore_instances:
            client = chromadb.PersistentClient(path=path_key)
            col_names = [c.name for c in client.list_collections()]
            if not col_names: return []
            _vectorstore_instances[path_key] = Chroma(client=client, collection_name=col_names[0], embedding_function=_embeddings)

        raw_docs = _vectorstore_instances[path_key].similarity_search_with_relevance_scores(question, k=k)
        return [{
            "text": doc.page_content,
            "raw_score": max(min(float(score), 1.0), 0.0),
            "weighted_score": max(min(float(score), 1.0), 0.0) * col["weight"],
            "collection": col["name"],
            "date": col["date"].strftime("%Y-%m-%d"),
            "weight": col["weight"],
            "heading": (doc.metadata or {}).get("heading", "Document Fragments"),
            "id": hashlib.md5(doc.page_content.encode("utf-8")).hexdigest(),
        } for doc, score in raw_docs]
    except Exception as e:
        print(f"  ✗ Thread DB Read fault on '{col['name']}': {e}")
        return []

def _collect_results(question: str, collections: List[Dict]) -> List[Dict]:
    all_results = []
    with ThreadPoolExecutor(max_workers=max(1, len(collections))) as executor:
        for future in [executor.submit(_query_single_collection, col, question, TOP_K_RETRIEVAL) for col in collections]:
            all_results.extend(future.result())
    seen = {}
    for r in all_results:
        if r["id"] not in seen or r["weighted_score"] > seen[r["id"]]["weighted_score"]: seen[r["id"]] = r
    return list(seen.values())

def _boost_results(results: List[Dict], query: str) -> None:
    target_terms = {w for w in set(re.findall(r"\w+", query.lower())) if len(w) > 3}
    for item in results:
        text_lower, heading_lower = item["text"].lower(), item["heading"].lower()
        item["weighted_score"] += min((0.15 if query.lower() in text_lower else 0.0) + sum(0.05 for w in target_terms if w in heading_lower) + sum(0.04 for w in target_terms if w in text_lower), 0.28)

def route(state: RAGState):
    print("\n[STEP 1: ROUTING]")
    state["collections"] = find_matching_collections(state["category"])
    print(f"├── Domain group: '{state['category']}'\n└── Registered collections: {[c['name'] for c in state['collections']]}")
    return state

def retrieve(state: RAGState):
    print("\n[STEP 2: RETRIEVAL]")
    retrieval_run = _create_langsmith_run(
        "Retrieval",
        run_type="tool",
        parent_run=state.get("trace_run"),
        inputs={
            "query": state["question"],
            "category": state["category"],
            "config_id": state.get("config_id"),
            "session_id": state.get("session_id"),
            "collection_names": [c["name"] for c in state["collections"][:MAX_COLLECTIONS_TO_QUERY]],
            "history_length": len(state["history"]),
        },
        tags=["iitkgp", "rag", "degree"],
    )
    if not state["collections"]:
        state["results"] = []
        _finalize_langsmith_run(
            retrieval_run,
            outputs={"retrieval_count": 0, "collection_names": []},
            metadata={"collection_names": [], "retrieval_count": 0},
        )
        return state

    print(f"├── Conversation depth: {len(state['history'])} turns\n├── Follow-up candidate -> {_followup_candidate(state['question'])}")
    primary = state["collections"][:MAX_COLLECTIONS_TO_QUERY]
    raw_results = _collect_results(state["question"], primary)
    _boost_results(raw_results, state["question"])
    
    def _sort(res): return sorted(res, key=lambda x: (-x["weighted_score"], x["collection"], x["id"]))[:TOP_K_RETRIEVAL]
    
    raw_sorted = _sort(raw_results)
    raw_top_score = raw_sorted[0]["weighted_score"] if raw_sorted else 0.0

    rewritten_query, chosen_results, is_followup = state["question"], raw_sorted, False

    if _followup_candidate(state["question"]) or raw_top_score < 0.45:
        candidate = rewrite_followup_query(state["question"], state["history"], trace_parent=retrieval_run)
        if candidate != state["question"]:
            rewritten_results = _collect_results(candidate, primary)
            _boost_results(rewritten_results, candidate)
            rewritten_sorted = _sort(rewritten_results)
            if (rewritten_sorted[0]["weighted_score"] if rewritten_sorted else 0.0) > raw_top_score + 0.06 or raw_top_score < MIN_RELEVANCE_SCORE:
                rewritten_query, chosen_results, is_followup = candidate, rewritten_sorted, True
            else:
                print("└── Rewrite did not improve retrieval enough. Keeping original query.")

    state.update({"rewritten_query": rewritten_query, "is_followup": is_followup, "results": chosen_results, "original_question": state["question"]})

    _finalize_langsmith_run(
        retrieval_run,
        outputs={
            "retrieval_count": len(chosen_results),
            "chunk_count": len(chosen_results),
            "rewritten_query": rewritten_query,
            "is_followup": is_followup,
            "collection_names": [c["name"] for c in primary],
            "top_source_documents": [
                {
                    "collection": r["collection"],
                    "heading": r["heading"],
                    "weighted_score": r["weighted_score"],
                }
                for r in chosen_results[:5]
            ],
        },
        metadata={
            "degree": state["category"],
            "config_id": state.get("config_id"),
            "session_id": state.get("session_id"),
            "collection_names": [c["name"] for c in primary],
            "retrieval_count": len(chosen_results),
            "chunk_count": len(chosen_results),
            "top_source_documents": [
                {
                    "collection": r["collection"],
                    "heading": r["heading"],
                    "weighted_score": r["weighted_score"],
                }
                for r in chosen_results[:5]
            ],
        },
    )
    print("\n========================= CHUNKS EXTRACTED FOR PROMPT CONTEXT ==========================")
    for idx, r in enumerate(chosen_results):
        print(f"  CHUNK #{idx+1} | Collection: {r['collection']} | Heading: {r['heading']}\n     ├── Raw Match Score: {r['raw_score']:.4f} | Unified Weighted Target: {r['weighted_score']:.4f}\n     └── Preview Context: {r['text'].replace(chr(10), ' ').strip()[:140]}...\n ──────────────────────────────────────────────────────────────────────────────────────────")
    print("===========================================================================================\n")
    return state

def generate(state: RAGState):
    print("[STEP 3: GENERATION]")
    if not state["results"] or state["results"][0]["weighted_score"] < MIN_RELEVANCE_SCORE:
        state["answer"] = "I don't have enough information in the provided documents to answer this safely."
        return state

    print(f"├── Relevance evaluation check: Maximum match vector yields score of {state['results'][0]['weighted_score']:.4f}")
    context_payload = [f"Source: {r['heading']}\nContent:\n{r['text']}" for r in state["results"][:FINAL_CONTEXT_CHUNKS]]
    assembled_context = ("\n\n---\n\n".join(context_payload))[:MAX_CONTEXT_CHARS]

    context_run = _create_langsmith_run(
        "Context Builder",
        run_type="tool",
        parent_run=state.get("trace_run"),
        inputs={
            "retrieval_count": len(state["results"]),
            "collection_names": [r["collection"] for r in state["results"][:FINAL_CONTEXT_CHUNKS]],
            "context_chunks": len(context_payload),
            "config_id": state.get("config_id"),
            "session_id": state.get("session_id"),
            "degree": state.get("category"),
        },
        tags=["iitkgp", "rag", "degree"],
    )
    _finalize_langsmith_run(
        context_run,
        outputs={
            "context_length": len(assembled_context),
            "chunks_used": len(context_payload),
        },
        metadata={
            "degree": state.get("category"),
            "config_id": state.get("config_id"),
            "session_id": state.get("session_id"),
            "collection_names": [r["collection"] for r in state["results"][:FINAL_CONTEXT_CHUNKS]],
            "context_chunks": len(context_payload),
        },
    )

    messages = [{"role": "system", "content": f"{SYSTEM_PROMPT}\n\n[CONTEXT EVIDENCE]:\n{assembled_context}"}]
    if state.get("is_followup", False) and state.get("rewritten_query") == state.get("question"):
        for interaction in state["history"][-MAX_HISTORY:]:
            messages.append({"role": interaction["role"], "content": interaction["content"]})
    messages.append({"role": "user", "content": state.get("rewritten_query", state["question"])})

    try:
        generation_start = time.perf_counter()
        generation_run = _create_langsmith_run(
            "Answer Generation",
            run_type="llm",
            parent_run=state.get("trace_run"),
            inputs={
                "model": "llama-3.3-70b-versatile",
                "query": state.get("rewritten_query", state["question"]),
                "context_chunks": len(context_payload),
                "config_id": state.get("config_id"),
                "session_id": state.get("session_id"),
                "degree": state.get("category"),
            },
            tags=["iitkgp", "rag", "degree"],
        )
        token_usage, usage_metadata = {"model_name": "llama-3.3-70b-versatile", "token_usage_unavailable": True}, None

        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            temperature=0.0,
            max_tokens=1024,
        )

        answer = response.choices[0].message.content.strip()
        token_usage, usage_metadata = _extract_langsmith_token_usage(response, "llama-3.3-70b-versatile")
        state["answer"] = (
            answer
            if answer
            else "I don't have enough information in the provided documents to answer this safely."
        )
        generation_latency_ms = round((time.perf_counter() - generation_start) * 1000, 2)
        _finalize_langsmith_run(
            generation_run,
            outputs={
                "answer_length": len(state["answer"]),
                "final_query": state.get("rewritten_query", state["question"]),
                "model_name": "llama-3.3-70b-versatile",
                "generation_latency_ms": generation_latency_ms,
            },
            metadata={
                **token_usage,
                "degree": state.get("category"),
                "config_id": state.get("config_id"),
                "session_id": state.get("session_id"),
                "response_latency_ms": generation_latency_ms,
                "retrieval_count": len(state["results"]),
                "collection_count": len({r["collection"] for r in state["results"]}),
            },
            usage_metadata=usage_metadata,
        )
    except Exception as e:
        print(f"└── ✗ Generation execution crash exception: {e}")
        generation_latency_ms = round((time.perf_counter() - generation_start) * 1000, 2)
        _finalize_langsmith_run(
            generation_run,
            error=str(e),
            metadata={
                **token_usage,
                "degree": state.get("category"),
                "config_id": state.get("config_id"),
                "session_id": state.get("session_id"),
                "response_latency_ms": generation_latency_ms,
                "retrieval_count": len(state["results"]),
                "collection_count": len({r["collection"] for r in state["results"]}),
            },
            usage_metadata=usage_metadata,
        )
        raise LLMServiceError("LLM generation request failed. Please try again later.") from e
    return state

print("[STARTUP] Compiling LangGraph State Machine Workflow Graph Architecture...")
_workflow = StateGraph(RAGState)
_workflow.add_node("route", route)
_workflow.add_node("retrieve", retrieve)
_workflow.add_node("generate", generate)
_workflow.set_entry_point("route")
_workflow.add_edge("route", "retrieve")
_workflow.add_edge("retrieve", "generate")
_workflow.add_edge("generate", END)
rag_pipeline = _workflow.compile()
print("[STARTUP] LangGraph Engine compilation complete and globally locked.\n")

def ask(category: str, question: str, history: List[Dict] = [], config_id: str = "default") -> tuple[str, List[Dict]]:
    cleaned_history = [{"role": m.get("role", "") if isinstance(m, dict) else getattr(m, "role", ""), "content": m.get("content", "") if isinstance(m, dict) else getattr(m, "content", "")} for m in history if (m.get("role", "") if isinstance(m, dict) else getattr(m, "role", "")) and (m.get("content", "") if isinstance(m, dict) else getattr(m, "content", ""))]
    start_time = time.perf_counter()

    pipeline_run = _create_langsmith_run(
        "IITKGP Chatbot Pipeline",
        run_type="chain",
        inputs={
            "category": category,
            "question": question,
            "config_id": config_id,
            "session_id": config_id,
            "history_length": len(cleaned_history),
        },
    )

    state = {
        "category": category,
        "question": question,
        "original_question": question,
        "rewritten_query": "",
        "history": cleaned_history,
        "collections": [],
        "results": [],
        "answer": "",
        "config_id": config_id,
        "session_id": config_id,
        "trace_run": pipeline_run,
    }

    try:
        output = rag_pipeline.invoke(state)
        answer = output["answer"]
    except Exception as exc:
        if pipeline_run is not None:
            _finalize_langsmith_run(
                pipeline_run,
                error=str(exc),
                metadata={
                    "category": category,
                    "config_id": config_id,
                    "session_id": config_id,
                    "response_latency_ms": round((time.perf_counter() - start_time) * 1000, 2),
                },
            )
        raise
    else:
        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
        if pipeline_run is not None:
            final_response_run = _create_langsmith_run(
                "Final Response",
                run_type="tool",
                parent_run=pipeline_run,
                inputs={
                    "answer_length": len(answer),
                    "retrieval_count": len(output["results"]),
                    "collection_names": [result["collection"] for result in output["results"]],
                    "config_id": config_id,
                    "session_id": config_id,
                    "degree": category,
                },
                tags=["iitkgp", "rag", "degree"],
            )
            _finalize_langsmith_run(
                final_response_run,
                outputs={
                    "answer_length": len(answer),
                    "retrieval_count": len(output["results"]),
                    "collection_names": [result["collection"] for result in output["results"]],
                    "latency_ms": elapsed_ms,
                },
                metadata={
                    "degree": category,
                    "config_id": config_id,
                    "session_id": config_id,
                    "collection_names": [result["collection"] for result in output["results"]],
                    "retrieval_count": len(output["results"]),
                    "collection_count": len({result["collection"] for result in output["results"]}),
                    "response_latency_ms": elapsed_ms,
                },
            )
            _finalize_langsmith_run(
                pipeline_run,
                outputs={
                    "answer": answer,
                    "collection_names": [result["collection"] for result in output["results"]],
                    "retrieval_count": len(output["results"]),
                },
                metadata={
                    "category": category,
                    "config_id": config_id,
                    "session_id": config_id,
                    "collection_names": [result["collection"] for result in output["results"]],
                    "retrieval_count": len(output["results"]),
                    "collection_count": len({result["collection"] for result in output["results"]}),
                    "response_latency_ms": elapsed_ms,
                },
            )

    try:
        store_conversation(config_id, category, question, answer)
    except Exception as e:
        print(f"[warning] Failed to store conversation: {e}")
    return answer, output["results"]