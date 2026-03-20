from dotenv import load_dotenv
from pathlib import Path
import os
import re
from datetime import datetime

load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env")

from typing import TypedDict, List, Dict
from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer
import chromadb

# ─── CONFIG ───────────────────────────────────────────────────────────────────

CHROMA_BASE = "../embeddings/embeddings_output/chroma_db"
MODEL_NAME  = "BAAI/bge-m3"

# Keywords used to match collection folders to each category
CATEGORY_KEYWORDS = {
    "UG"     : ["ug", "undergraduate", "btech", "bsc", "ba_", "bcom"],
    "PG"     : ["pg", "postgraduate", "msc", "ma_", "mcom"],
    "PhD"    : ["phd", "doctoral", "doctorate", "research_scholar"],
    "M.Tech" : ["mtech", "m_tech", "mtech"],
    "Other"  : ["dsc", "mbm", "mcp"],   # matches everything
}

# ─── Embeddings wrapper ───────────────────────────────────────────────────────

class BGEEmbeddings(Embeddings):
    _instance = None  # singleton to avoid reloading model

    def __new__(cls, model_name: str = MODEL_NAME):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.model = SentenceTransformer(model_name)
        return cls._instance

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        prefixed = [f"Represent this document for retrieval: {t}" for t in texts]
        return self.model.encode(prefixed, normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self.model.encode(
            f"Represent this query for retrieval: {text}",
            normalize_embeddings=True
        ).tolist()

_embeddings = BGEEmbeddings()

# ─── Router: find matching ChromaDB folders ───────────────────────────────────

def parse_collection_date(folder_name: str) -> datetime:
    """Extract date from folder name like 'regulations_UG__20260310'"""
    match = re.search(r'__(\d{8})$', folder_name)
    if match:
        try:
            return datetime.strptime(match.group(1), "%Y%m%d")
        except ValueError:
            pass
    return datetime.min   # fallback: treat as oldest


def find_matching_collections(category: str) -> List[Dict]:
    """
    Scan chroma_db/ for folders matching the selected category.
    Returns list of dicts sorted by date descending, with a recency_weight.
    """
    base = Path(CHROMA_BASE)
    if not base.exists():
        return []

    keywords = CATEGORY_KEYWORDS.get(category, [])
    matched  = []

    for folder in base.iterdir():
        if not folder.is_dir():
            continue

        folder_lower = folder.name.lower()

        # "Other" matches everything; else check keywords
        if category == "Other" or any(kw in folder_lower for kw in keywords):
            matched.append({
                "path"  : str(folder),
                "name"  : folder.name,
                "date"  : parse_collection_date(folder.name),
            })

    if not matched:
        return []

    # Sort newest → oldest
    matched.sort(key=lambda x: x["date"], reverse=True)

    # Assign recency weights: newest = 1.0, each older step loses 0.15 (min 0.4)
    for i, m in enumerate(matched):
        m["weight"] = max(1.0 - i * 0.15, 0.4)

    return matched


# ─── Weighted retrieval across multiple collections ───────────────────────────

def retrieve_from_collections(question: str, collections: List[Dict], k: int = 5) -> List[Dict]:
    """
    Query each matching ChromaDB collection, weight the results by recency,
    merge, deduplicate, and return top-k chunks with metadata.
    """
    scored_results: List[Dict] = []

    for col in collections:
        try:
            client = chromadb.PersistentClient(path=col["path"])
            col_names = [c.name for c in client.list_collections()]
            if not col_names:
                continue

            # Each folder has exactly one collection (same name as folder)
            vectorstore = Chroma(
                client=chromadb.PersistentClient(path=col["path"]),
                collection_name=col_names[0],
                embedding_function=_embeddings,
            )

            # Get more than k so we have room to re-rank
            raw_docs = vectorstore.similarity_search_with_relevance_scores(question, k=k * 2)

            for doc, score in raw_docs:
                weighted_score = score * col["weight"]
                scored_results.append({
                    "text"           : doc.page_content,
                    "raw_score"      : score,
                    "weighted_score" : weighted_score,
                    "collection"     : col["name"],
                    "date"           : col["date"].strftime("%Y-%m-%d"),
                    "weight"         : col["weight"],
                })

        except Exception as e:
            print(f"  ✗ Could not query {col['name']}: {e}")
            continue

    # Deduplicate by text fingerprint, keep highest weighted score
    seen: Dict[str, Dict] = {}
    for r in scored_results:
        fp = r["text"][:100]
        if fp not in seen or r["weighted_score"] > seen[fp]["weighted_score"]:
            seen[fp] = r

    # Sort by weighted score and return top-k
    final = sorted(seen.values(), key=lambda x: x["weighted_score"], reverse=True)
    return final[:k]


# ─── State ────────────────────────────────────────────────────────────────────

class RAGState(TypedDict):
    category    : str
    question    : str
    collections : List[Dict]
    results     : List[Dict]
    answer      : str


# ─── LLM ──────────────────────────────────────────────────────────────────────

_llm = ChatOllama(
    model    = "gpt-oss:120b",
    base_url = os.getenv("OLLAMA_BASE_URL"),
    api_key  = os.getenv("OLLAMA_API_KEY"),
    temperature = 0.1,
)

SYSTEM_PROMPT = """You are a helpful assistant answering questions about university regulations.
You answer ONLY from the provided context. 
Try to understand the user query, and based on the context, answer it to the best of your abilities, else
If the context does not contain enough information, respond with exactly:
"I don't have enough information in the {category} regulations to answer this."

Context (ordered by relevance and recency):
{context}"""

# ─── Nodes ────────────────────────────────────────────────────────────────────

def route(state: RAGState) -> RAGState:
    """Find all ChromaDB collections matching the selected category."""
    collections = find_matching_collections(state["category"])
    print(f"[route] Category '{state['category']}' → {len(collections)} collection(s) found")
    for c in collections:
        print(f"  • {c['name']}  (date: {c['date'].strftime('%Y-%m-%d')}, weight: {c['weight']})")
    state["collections"] = collections
    return state


def retrieve(state: RAGState) -> RAGState:
    """Retrieve and weight results across all matched collections."""
    if not state["collections"]:
        state["results"] = []
        return state

    results = retrieve_from_collections(state["question"], state["collections"], k=6)
    print(f"[retrieve] Got {len(results)} weighted chunks")
    state["results"] = results
    return state


def generate(state: RAGState) -> RAGState:
    """Generate answer strictly from retrieved context."""
    if not state["results"]:
        state["answer"] = (
            f"I don't have enough information in the {state['category']} regulations to answer this."
        )
        return state

    # Build context with source labels so LLM knows provenance
    context_parts = []
    for i, r in enumerate(state["results"], 1):
        context_parts.append(
            f"[Source {i} | {r['collection']} | {r['date']}]\n{r['text']}"
        )
    context_text = "\n\n---\n\n".join(context_parts)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(
            category=state["category"],
            context=context_text
        )},
        {"role": "user", "content": state["question"]},
    ]

    response = _llm.invoke(messages)
    state["answer"] = response.content
    return state


# ─── Build Graph ──────────────────────────────────────────────────────────────

def build_graph():
    graph = StateGraph(RAGState)
    graph.add_node("route",    route)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.set_entry_point("route")
    graph.add_edge("route",    "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    return graph.compile()

rag_pipeline = build_graph()


def ask(category: str, question: str) -> tuple[str, List[Dict]]:
    """Returns (answer, sources) for display in UI."""
    result = rag_pipeline.invoke({
        "category"   : category,
        "question"   : question,
        "collections": [],
        "results"    : [],
        "answer"     : "",
    })
    return result["answer"], result["results"]