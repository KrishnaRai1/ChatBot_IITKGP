from dotenv import load_dotenv
from pathlib import Path

import os
import re
import hashlib

from datetime import datetime
from typing import TypedDict, List, Dict

import chromadb

from langgraph.graph import (
    StateGraph,
    END,
)

from langchain_ollama import ChatOllama
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from sentence_transformers import (
    SentenceTransformer
)

# ─────────────────────────────────────────────────────────────────────────────
# ENV
# ─────────────────────────────────────────────────────────────────────────────

load_dotenv(
    dotenv_path=(
        Path(__file__).parent.parent
        / ".env"
    )
)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

CHROMA_BASE = (
    "../embeddings/"
    "embeddings_output/chroma_db"
)

MODEL_NAME = "BAAI/bge-m3"

# Smaller history improves latency
MAX_HISTORY = 4

# Smaller context improves local LLM quality
MAX_CONTEXT_CHARS = 1400

# Focused retrieval
TOP_K_RETRIEVAL = 4

# Final context chunks
FINAL_CONTEXT_CHUNKS = 2

# Retrieval threshold
MIN_RELEVANCE_SCORE = 0.32

CATEGORY_KEYWORDS = {

    "UG": [
        "ug",
        "undergraduate",
        "btech",
        "bsc",
        "ba_",
        "bcom",
    ],

    "PG": [
        "pg",
        "postgraduate",
        "msc",
        "ma_",
        "mcom",
    ],

    "PhD": [
        "phd",
        "doctoral",
        "doctorate",
        "research_scholar",
    ],

    "M.Tech": [
        "mtech",
        "m_tech",
    ],

    "MBA": [
        "mba",
    ],

    "MCP": [
        "mcp",
    ],

    "MDM": [
        "mdm",
    ],

    "Other": [],
}

# ─────────────────────────────────────────────────────────────────────────────
# EMBEDDINGS
# ─────────────────────────────────────────────────────────────────────────────


class BGEEmbeddings(Embeddings):

    _instance = None

    def __new__(
        cls,
        model_name: str = MODEL_NAME
    ):

        if cls._instance is None:

            cls._instance = super().__new__(
                cls
            )

            cls._instance.model = (
                SentenceTransformer(
                    model_name
                )
            )

        return cls._instance

    def embed_documents(
        self,
        texts: List[str]
    ) -> List[List[float]]:

        prefixed = [

            f"Represent this document "
            f"for retrieval: {t}"

            for t in texts
        ]

        return self.model.encode(

            prefixed,

            normalize_embeddings=True
        ).tolist()

    def embed_query(
        self,
        text: str
    ) -> List[float]:

        return self.model.encode(

            f"Represent this query "
            f"for retrieval: {text}",

            normalize_embeddings=True
        ).tolist()


print(
    "[startup] Loading embeddings..."
)

_embeddings = BGEEmbeddings()

print(
    "[startup] Embeddings ready."
)

# ─────────────────────────────────────────────────────────────────────────────
# LLM
# ─────────────────────────────────────────────────────────────────────────────

_llm = ChatOllama(

    model="mistral",

    base_url=os.getenv(
        "OLLAMA_BASE_URL"
    ),

    api_key=os.getenv(
        "OLLAMA_API_KEY"
    ),

    temperature=0,

    num_predict=220,

    top_k=20,

    top_p=0.8,
)

# ─────────────────────────────────────────────────────────────────────────────
# SYSTEM PROMPT
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """
You are an IIT Kharagpur regulations assistant.

STRICT RULES:
- Answer ONLY from provided context
- Be concise and direct
- Maintain topic continuity
- Understand followup questions
- Never hallucinate
- Never assume
- Never use outside knowledge
- If answer is unclear, say:
"I don't have enough information in the regulations to answer this."

RESPONSE STYLE:
- Give concise direct answers whenever not much information asked
- Maximum 5 bullet points
- Avoid repetition
- Do not explain unrelated regulations
- Keep answer under 120 words whenever possible
"""


# ─────────────────────────────────────────────────────────────────────────────
# STATE
# ─────────────────────────────────────────────────────────────────────────────


class RAGState(TypedDict):

    category: str

    question: str

    rewritten_query: str

    history: List[Dict]

    collections: List[Dict]

    results: List[Dict]

    answer: str

# ─────────────────────────────────────────────────────────────────────────────
# COLLECTION ROUTING
# ─────────────────────────────────────────────────────────────────────────────


def parse_collection_date(
    folder_name: str
):

    match = re.search(
        r"__(\d{8})$",
        folder_name
    )

    if match:

        try:

            return datetime.strptime(
                match.group(1),
                "%Y%m%d"
            )

        except ValueError:
            pass

    return datetime.min


def find_matching_collections(
    category: str
):

    base = Path(CHROMA_BASE)

    if not base.exists():
        return []

    keywords = CATEGORY_KEYWORDS.get(
        category,
        []
    )

    matched = []

    for folder in base.iterdir():

        if not folder.is_dir():
            continue

        folder_lower = (
            folder.name.lower()
        )

        if (

            category == "Other"

            or any(
                kw in folder_lower
                for kw in keywords
            )
        ):

            matched.append({

                "path": str(folder),

                "name": folder.name,

                "date": parse_collection_date(
                    folder.name
                ),
            })

    matched.sort(

        key=lambda x: x["date"],

        reverse=True
    )

    # Recency weighting
    for i, m in enumerate(matched):

        m["weight"] = max(

            1.0 - i * 0.15,

            0.4
        )

    return matched

# ─────────────────────────────────────────────────────────────────────────────
# TOPIC DETECTION
# ─────────────────────────────────────────────────────────────────────────────


TOPIC_KEYWORDS = {

    "attendance": [
        "attendance",
        "attend",
        "absence",
        "absent",
        "debarred",
        "short attendance",
    ],

    "hostel": [
        "hostel",
        "hall",
        "mess",
    ],

    "exam": [
        "exam",
        "supplementary",
        "grade",
        "cgpa",
        "end semester",
        "mid semester",
        "fail",
    ],

    "registration": [
        "registration",
        "register",
    ],

    "thesis": [
        "btp",
        "project",
        "thesis",
    ],
}

def detect_topic(text: str):

    text = text.lower()

    scores = {}

    for topic, keywords in (
        TOPIC_KEYWORDS.items()
    ):

        score = 0

        for kw in keywords:

            if kw in text:
                score += 1

        scores[topic] = score

    best_topic = max(
        scores,
        key=scores.get
    )

    # Require minimum confidence
    if scores[best_topic] < 1:
        return ""

    return best_topic

# ─────────────────────────────────────────────────────────────────────────────
# FOLLOWUP QUERY REWRITING
# ─────────────────────────────────────────────────────────────────────────────


AMBIGUOUS_WORDS = {

    "it",
    "that",
    "this",
    "those",
    "them",
    "there",
}

AMBIGUOUS_PHRASES = [

    "what if",

    "what about",

    "can i",

    "should i",

    "is it",
]


def rewrite_followup_query(
    question: str,
    history: List[Dict]
):

    q = question.lower()

    should_rewrite = False

    if len(q.split()) <= 10:
        should_rewrite = True

    for word in AMBIGUOUS_WORDS:

        if re.search(
            rf"\b{word}\b",
            q
        ):
            should_rewrite = True

    for phrase in AMBIGUOUS_PHRASES:

        if phrase in q:
            should_rewrite = True

    if not should_rewrite:
        return question

    detected_topic = ""

    previous_user_question = ""

    for msg in reversed(history):

        if msg["role"] != "user":
            continue

        if not previous_user_question:
            previous_user_question = msg[
                "content"
            ]

        detected_topic = detect_topic(
            msg["content"]
        )

        if detected_topic:
            break

    if not detected_topic:
        return question

    # STRONG contextual rewriting

    rewritten = (

        f"IIT Kharagpur "
        f"{detected_topic} regulations. "

        f"Conversation topic: "
        f"{previous_user_question}. "

        f"Followup question: "
        f"{question}. "

        f"Interpret followup strictly "
        f"in context of "
        f"{detected_topic} regulations."
    )

    return rewritten

# ─────────────────────────────────────────────────────────────────────────────
# SINGLE COLLECTION QUERY
# ─────────────────────────────────────────────────────────────────────────────


def _query_single_collection(
    col: Dict,
    question: str,
    k: int
):

    try:

        client = chromadb.PersistentClient(
            path=col["path"]
        )

        col_names = [

            c.name
            for c in client.list_collections()
        ]

        if not col_names:
            return []

        vectorstore = Chroma(

            client=client,

            collection_name=col_names[0],

            embedding_function=_embeddings,
        )

        raw_docs = (
            vectorstore
            .similarity_search_with_relevance_scores(
                question,
                k=k
            )
        )

        results = []

        for doc, score in raw_docs:

            normalized_score = max(

                min(float(score), 1.0),

                0.0
            )

            metadata = (
                doc.metadata
                if doc.metadata
                else {}
            )

            results.append({

                "text": doc.page_content,

                "raw_score": normalized_score,

                "weighted_score": (
                    normalized_score
                    * col["weight"]
                ),

                "collection": col["name"],

                "date": col["date"].strftime(
                    "%Y-%m-%d"
                ),

                "weight": col["weight"],

                "heading": metadata.get(
                    "heading",
                    "General"
                ),

                "chunk_type": metadata.get(
                    "chunk_type",
                    "regulation"
                ),
            })

        return results

    except Exception as e:

        print(
            f"✗ Could not query "
            f"{col['name']}: {e}"
        )

        return []

# ─────────────────────────────────────────────────────────────────────────────
# RETRIEVAL
# ─────────────────────────────────────────────────────────────────────────────


def retrieve_from_collections(
    question: str,
    collections: List[Dict],
    k: int = TOP_K_RETRIEVAL
):

    if not collections:
        return []

    collections = collections[:2]

    all_results = []

    for col in collections:

        try:

            results = (
                _query_single_collection(
                    col,
                    question,
                    k
                )
            )

            all_results.extend(results)

        except Exception as e:

            print(
                f"✗ {col['name']} failed: {e}"
            )

    # ─────────────────────────────────────────
    # DEDUPLICATION
    # ─────────────────────────────────────────

    seen = {}

    for r in all_results:

        fingerprint = hashlib.md5(

            r["text"]
            .encode("utf-8")

        ).hexdigest()

        if (

            fingerprint not in seen

            or r["weighted_score"]
            > seen[fingerprint][
                "weighted_score"
            ]
        ):

            seen[fingerprint] = r

    # ─────────────────────────────────────────
    # LIGHTWEIGHT RERANKING
    # ─────────────────────────────────────────

    question_lower = question.lower()

    for r in seen.values():

        bonus = 0.0

        text_lower = (
            r["text"].lower()
        )

        if (
            "attendance" in question_lower
            and "attendance" in text_lower
        ):
            bonus += 0.10

        if (
            "hostel" in question_lower
            and "hostel" in text_lower
        ):
            bonus += 0.10

        if (
            "exam" in question_lower
            and "exam" in text_lower
        ):
            bonus += 0.10

        r["weighted_score"] += bonus

    final = sorted(

        seen.values(),

        key=lambda x: x[
            "weighted_score"
        ],

        reverse=True
    )

    return final[:k]

def validate_retrieval_alignment(
    query: str,
    results: List[Dict]
):

    """
    Semantic grounding validation.

    Prevents hallucinations while
    allowing flexible natural queries.
    """

    if not results:
        return False

    query_words = set(

        re.findall(
            r"\w+",
            query.lower()
        )
    )

    stopwords = {

        "what",
        "is",
        "are",
        "the",
        "a",
        "an",
        "if",
        "i",
        "or",
        "to",
        "of",
        "and",
        "in",
        "on",
        "for",
        "it",
        "able",
        "not",
        "tell",
        "me",
        "all",
        "complete",
    }

    query_words = {

        w for w in query_words
        if (
            w not in stopwords
            and len(w) > 2
        )
    }

    if not query_words:
        return False

    matched_words = set()

    combined_text = ""

    for r in results[:2]:

        combined_text += (
            " "
            + r["text"].lower()
        )

    for word in query_words:

        # relaxed semantic matching

        if word in combined_text:
            matched_words.add(word)

            continue

        # singular/plural flexibility

        if (
            word.endswith("s")
            and word[:-1] in combined_text
        ):

            matched_words.add(word)

            continue

        if (
            (word + "s")
            in combined_text
        ):

            matched_words.add(word)

            continue

    alignment = (
        len(matched_words)
        / len(query_words)
    )

    print(
        f"[alignment score] "
        f"{alignment:.2f}"
    )

    return alignment >= 0.25

# ─────────────────────────────────────────────────────────────────────────────
# GRAPH NODES
# ─────────────────────────────────────────────────────────────────────────────


def route(state: RAGState):

    collections = (
        find_matching_collections(
            state["category"]
        )
    )

    state["collections"] = collections

    return state


def retrieve(state: RAGState):

    if not state["collections"]:

        state["results"] = []

        return state

    trimmed_history = (
        state["history"][
            -MAX_HISTORY:
        ]
    )

    rewritten_query = (
        rewrite_followup_query(
            state["question"],
            trimmed_history
        )
    )

    print(
        f"\n[retrieval query]"
    )

    print(rewritten_query)

    results = (
        retrieve_from_collections(

            rewritten_query,

            state["collections"],

            k=TOP_K_RETRIEVAL
        )
    )

    state["results"] = results
    state["rewritten_query"] = rewritten_query

    return state


def generate(state: RAGState):

    if not state["results"]:

        state["answer"] = (
            "I don't have enough "
            "information in the "
            "regulations to answer this."
        )

        return state

    top_score = (
        state["results"][0][
            "weighted_score"
        ]
    )

    aligned = validate_retrieval_alignment(

        state.get(
            "rewritten_query",
            state["question"]
        ),

        state["results"]
    )

    if not aligned:

        detected_topic = detect_topic(
            state["question"]
        )

        if not detected_topic:

            for msg in reversed(
                state["history"]
            ):

                if msg["role"] != "user":
                    continue

                detected_topic = detect_topic(
                    msg["content"]
                )

                if detected_topic:
                    break

        if detected_topic:

            state["answer"] = (

                f"Your question is unclear "
                f"in context of {detected_topic} "
                f"regulations. "

                f"Please ask a more specific "
                f"question."
            )

        else:

            state["answer"] = (

                "I could not find clear "
                "regulation information "
                "matching your question. "

                "Please ask a more specific "
                "question related to IIT "
                "Kharagpur regulations."
            )

        return state

    if top_score < MIN_RELEVANCE_SCORE:

        state["answer"] = (
            "I could not find "
            "reliable regulation "
            "information for this query."
        )

        return state

    # ─────────────────────────────────────────
    # CONTEXT ASSEMBLY
    # ─────────────────────────────────────────

    top_chunks = state["results"][
        :FINAL_CONTEXT_CHUNKS
    ]

    context_parts = []

    for r in top_chunks:

        context_parts.append(

            f"""
Heading:
{r['heading']}

Content:
{r['text']}
"""
        )

    context_text = "\n\n".join(
        context_parts
    )

    context_text = context_text[
        :MAX_CONTEXT_CHARS
    ]

    trimmed_history = (
        state["history"][
            -MAX_HISTORY:
        ]
    )

    messages = [

        {
            "role": "system",

            "content": (
                SYSTEM_PROMPT
                + "\n\nContext:\n"
                + context_text
            ),
        }
    ]

    for turn in trimmed_history:

        messages.append({

            "role": turn["role"],

            "content": turn["content"]
        })

    messages.append({

        "role": "user",

        "content": state["question"]
    })

    response = _llm.invoke(
        messages
    )

    answer = (
        response.content.strip()
    )

    if not answer:

        answer = (
            "I don't have enough "
            "information in the "
            "regulations to answer this."
        )

    state["answer"] = answer

    return state

# ─────────────────────────────────────────────────────────────────────────────
# BUILD GRAPH
# ─────────────────────────────────────────────────────────────────────────────


def build_graph():

    graph = StateGraph(RAGState)

    graph.add_node(
        "route",
        route
    )

    graph.add_node(
        "retrieve",
        retrieve
    )

    graph.add_node(
        "generate",
        generate
    )

    graph.set_entry_point(
        "route"
    )

    graph.add_edge(
        "route",
        "retrieve"
    )

    graph.add_edge(
        "retrieve",
        "generate"
    )

    graph.add_edge(
        "generate",
        END
    )

    return graph.compile()


rag_pipeline = build_graph()

# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────────────────────────────────────


def ask(
    category: str,
    question: str,
    history: List[Dict] = []
):

    cleaned_history = []

    for msg in history:

        role = ""
        content = ""

        if isinstance(msg, dict):

            role = msg.get(
                "role",
                ""
            )

            content = msg.get(
                "content",
                ""
            )

        else:

            role = getattr(
                msg,
                "role",
                ""
            )

            content = getattr(
                msg,
                "content",
                ""
            )

        if role and content:

            cleaned_history.append({

                "role": role,

                "content": content
            })

    result = rag_pipeline.invoke({

        "category": category,

        "question": question,

        "history": cleaned_history,

        "collections": [],

        "results": [],

        "answer": "",
    })

    return (
        result["answer"],
        result["results"]
    )