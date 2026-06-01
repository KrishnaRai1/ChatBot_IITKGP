import argparse
import json
import re
import hashlib
import numpy as np
from pathlib import Path
from tqdm import tqdm
from collections import Counter
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
MD_FILE = "../docling-converter/output/regulations_UG_corrected.md"
JSON_FILE = "../docling-converter/output/regulations_UG_corrected.json"
OUTPUT_DIR = Path("embeddings_output")
MODEL_NAME = "BAAI/bge-m3"
CHUNK_SIZE = 300
CHUNK_OVERLAP = 40
BATCH_SIZE = 32

HEADING_PATTERN = re.compile(
    r"""(^\d+(\.\d+)*[\)\.]?\s+.+|^CHAPTER\b.*|^SECTION\b.*|^APPENDIX\b.*|^[A-Z][A-Z\s]{4,}$)""",
    re.IGNORECASE | re.VERBOSE,
)

def detect_heading(text: str) -> bool:
    return bool(HEADING_PATTERN.match(text.strip()))

def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()

def chunk_text(text: str, category: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    text = clean_text(text)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size * 4,
        chunk_overlap=overlap * 4,
        separators=["\n\n", "\n", ".", " ", ""],
        keep_separator=True
    )
    
    paragraphs = text.split("\n\n")
    chunks = []
    chunk_index = 0
    current_heading = "General Regulations"

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        lines = para.splitlines()
        if lines and detect_heading(lines[0].strip()):
            current_heading = lines[0].strip()

        split_texts = text_splitter.split_text(para)
        for chunk_str in split_texts:
            chunks.append({
                "chunk_id": chunk_index,
                "text": chunk_str,
                "source": "markdown",
                "heading": current_heading,
                "chunk_type": "regulation",
                "category": category
            })
            chunk_index += 1
            
    return chunks

def extract_json_chunks(json_file: str, category: str):
    with open(json_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    chunks = []
    chunk_index = 0
    batches = data if isinstance(data, list) else [data]

    for batch in batches:
        content = batch.get("content", batch)
        for table in content.get("tables", []):
            try:
                grid = table.get("data", {}).get("grid", [])
                if not grid or len(grid) < 2:
                    continue
                
                headers = [cell.get("text", "").strip() for cell in grid[0]]
                rows = []
                for row_idx in range(1, len(grid)):
                    cells = [cell.get("text", "").strip() for cell in grid[row_idx]]
                    mapped_row = " | ".join(f"{headers[i]}: {cells[i]}" if i < len(headers) else cells[i] for i in range(len(cells)))
                    rows.append(mapped_row)

                table_text = "\n".join(rows)
                table_text = clean_text(table_text)

                if len(table_text) < 80:
                    continue

                chunks.append({
                    "chunk_id": f"table_{chunk_index}",
                    "text": table_text,
                    "source": "table",
                    "heading": "Structured Data Table",
                    "chunk_type": "table",
                    "category": category
                })
                chunk_index += 1
            except Exception:
                continue
    return chunks

def generate_dynamic_vocab(chunks) -> list:
    """Extracts words appearing 3+ times to build a domain-specific dictionary."""
    print("Generating dynamic institutional vocabulary...")
    all_text = " ".join([c["text"].lower() for c in chunks])
    words = re.findall(r"\b[a-z]{3,}\b", all_text)
    word_counts = Counter(words)
    return [word for word, count in word_counts.items() if count >= 3]

def embed_chunks(chunks, model, batch_size: int = BATCH_SIZE):
    texts = [c["text"] for c in chunks]
    all_embeddings = []
    print(f"\nEmbedding {len(texts)} chunks in batches of {batch_size}...")
    for i in tqdm(range(0, len(texts), batch_size)):
        batch = texts[i : i + batch_size]
        embs = model.encode(batch, normalize_embeddings=True, show_progress_bar=False)
        all_embeddings.append(embs)
    return np.vstack(all_embeddings)

def main(md_file: str = MD_FILE, json_file: str = JSON_FILE, output_dir: str | Path = OUTPUT_DIR, model_name: str = MODEL_NAME, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP, batch_size: int = BATCH_SIZE):
    md_path, json_path, output_path = Path(md_file), Path(json_file), Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Auto-detect category from filename (e.g., regulations_UG -> UG)
    file_stem = md_path.stem.upper()
    category = "UG" if "UG" in file_stem else "PG" if "PG" in file_stem else "GENERAL"

    print(f"Loading markdown from {md_path}...")
    md_text = md_path.read_text(encoding="utf-8")
    md_chunks = chunk_text(md_text, category=category, chunk_size=chunk_size, overlap=overlap)
    
    print("Loading JSON tables...")
    json_chunks = extract_json_chunks(json_path, category=category)

    all_chunks = md_chunks + json_chunks
    seen = set()
    unique_chunks = []

    for c in all_chunks:
        fingerprint = hashlib.md5(c["text"].encode("utf-8")).hexdigest()
        if fingerprint not in seen:
            seen.add(fingerprint)
            unique_chunks.append(c)

    for i, c in enumerate(unique_chunks):
        c["chunk_id"] = i

    # Build and save dynamic vocabulary
    domain_vocab = generate_dynamic_vocab(unique_chunks)
    vocab_path = output_path / "domain_vocab.json"
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(domain_vocab, f, indent=2)
    print(f"✓ Dynamic vocabulary saved ({len(domain_vocab)} terms) → {vocab_path}")

    print(f"\nTotal unique chunks: {len(unique_chunks)}")
    print(f"Loading model: {model_name}")
    model = SentenceTransformer(model_name)

    embeddings = embed_chunks(unique_chunks, model, batch_size=batch_size)
    
    chunks_path = output_path / "chunks.json"
    emb_path = output_path / "embeddings.npy"

    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(unique_chunks, f, indent=2, ensure_ascii=False)
    np.save(emb_path, embeddings)

    print(f"✓ Chunks saved → {chunks_path}")
    print(f"✓ Embeddings saved → {emb_path}")

if __name__ == "__main__":
    main()

# import json
# import re
# import numpy as np
# from pathlib import Path
# from tqdm import tqdm
# from sentence_transformers import SentenceTransformer

# # ─── CONFIG ───────────────────────────────────────────────────────────────────

# MD_FILE   = "../docling-converter/output/regulations_UG_corrected.md"
# JSON_FILE = "../docling-converter/output/regulations_UG_corrected.json"
# OUTPUT_DIR = Path("embeddings_output")

# # Best open-source retrieval model (multilingual, 8192 ctx, MTEB SOTA)
# # Swap to "BAAI/bge-large-en-v1.5" if you want faster English-only
# MODEL_NAME = "BAAI/bge-m3"

# CHUNK_SIZE    = 512    # tokens approx (chars / 4 ≈ tokens)
# CHUNK_OVERLAP = 64     # overlap between chunks to preserve context
# BATCH_SIZE    = 32     # lower to 8 if you run out of memory

# # ─── CHUNKING ─────────────────────────────────────────────────────────────────

# def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[dict]:
#     """
#     Splits text into overlapping chunks, respecting paragraph boundaries where possible.
#     Returns list of dicts with chunk text and metadata.
#     """
#     # Normalize whitespace
#     text = re.sub(r'\n{3,}', '\n\n', text.strip())
#     paragraphs = text.split('\n\n')

#     chunks = []
#     current_chunk = []
#     current_len   = 0
#     chunk_index   = 0

#     for para in paragraphs:
#         para = para.strip()
#         if not para:
#             continue

#         para_len = len(para) // 4  # rough token estimate

#         # If single paragraph exceeds chunk size, split by sentence
#         if para_len > chunk_size:
#             sentences = re.split(r'(?<=[.!?])\s+', para)
#             for sent in sentences:
#                 sent_len = len(sent) // 4
#                 if current_len + sent_len > chunk_size and current_chunk:
#                     chunk_text_str = ' '.join(current_chunk)
#                     chunks.append({"chunk_id": chunk_index, "text": chunk_text_str, "source": "md"})
#                     chunk_index += 1
#                     # Keep overlap
#                     overlap_tokens = 0
#                     overlap_buf = []
#                     for s in reversed(current_chunk):
#                         overlap_tokens += len(s) // 4
#                         if overlap_tokens > overlap:
#                             break
#                         overlap_buf.insert(0, s)
#                     current_chunk = overlap_buf
#                     current_len   = sum(len(s) // 4 for s in current_chunk)
#                 current_chunk.append(sent)
#                 current_len += sent_len
#         else:
#             if current_len + para_len > chunk_size and current_chunk:
#                 chunk_text_str = '\n\n'.join(current_chunk)
#                 chunks.append({"chunk_id": chunk_index, "text": chunk_text_str, "source": "md"})
#                 chunk_index += 1
#                 # Keep overlap
#                 overlap_tokens = 0
#                 overlap_buf = []
#                 for p in reversed(current_chunk):
#                     overlap_tokens += len(p) // 4
#                     if overlap_tokens > overlap:
#                         break
#                     overlap_buf.insert(0, p)
#                 current_chunk = overlap_buf
#                 current_len   = sum(len(p) // 4 for p in current_chunk)
#             current_chunk.append(para)
#             current_len += para_len

#     # Flush remaining
#     if current_chunk:
#         chunks.append({"chunk_id": chunk_index, "text": '\n\n'.join(current_chunk), "source": "md"})

#     return chunks


# def extract_json_chunks(json_file: str) -> list[dict]:
#     """
#     Extracts table and structured text chunks from docling JSON output.
#     Tables are kept as self-contained chunks since they carry dense information.
#     """
#     with open(json_file, "r", encoding="utf-8") as f:
#         data = json.load(f)

#     chunks = []
#     chunk_index = 0

#     # docling JSON is a list of page-batch dicts
#     batches = data if isinstance(data, list) else [data]

#     for batch in batches:
#         content = batch.get("content", batch)  # handle both formats

#         # Extract tables
#         for table in content.get("tables", []):
#             try:
#                 # Flatten table grid to text
#                 grid = table.get("data", {}).get("grid", [])
#                 rows = []
#                 for row in grid:
#                     cells = [cell.get("text", "").strip() for cell in row]
#                     rows.append(" | ".join(cells))
#                 table_text = "\n".join(rows)
#                 if table_text.strip():
#                     chunks.append({
#                         "chunk_id": f"table_{chunk_index}",
#                         "text": table_text,
#                         "source": "json_table"
#                     })
#                     chunk_index += 1
#             except Exception:
#                 continue

#         # Extract body text items not captured in MD
#         for item in content.get("texts", []):
#             text = item.get("text", "").strip()
#             if text and len(text) > 50:  # skip trivial snippets
#                 chunks.append({
#                     "chunk_id": f"text_{chunk_index}",
#                     "text": text,
#                     "source": "json_text"
#                 })
#                 chunk_index += 1

#     return chunks


# # ─── EMBEDDINGS ───────────────────────────────────────────────────────────────

# def embed_chunks(chunks: list[dict], model: SentenceTransformer) -> np.ndarray:
#     texts = [c["text"] for c in chunks]
#     all_embeddings = []

#     print(f"\nEmbedding {len(texts)} chunks in batches of {BATCH_SIZE}...")
#     for i in tqdm(range(0, len(texts), BATCH_SIZE)):
#         batch = texts[i : i + BATCH_SIZE]
#         # BGE models benefit from this prefix for retrieval passages
#         batch = [f"Represent this document for retrieval: {t}" for t in batch]
#         embs = model.encode(batch, normalize_embeddings=True, show_progress_bar=False)
#         all_embeddings.append(embs)

#     return np.vstack(all_embeddings)


# # ─── MAIN ─────────────────────────────────────────────────────────────────────

# def main():
#     OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

#     # 1. Load and chunk markdown
#     print("Loading markdown...")
#     md_text = Path(MD_FILE).read_text(encoding="utf-8")
#     md_chunks = chunk_text(md_text)
#     print(f"  → {len(md_chunks)} chunks from markdown")

#     # 2. Extract structured chunks from JSON (tables etc.)
#     print("Loading JSON...")
#     json_chunks = extract_json_chunks(JSON_FILE)
#     print(f"  → {len(json_chunks)} chunks from JSON (tables + text)")

#     # 3. Merge and deduplicate by text fingerprint
#     all_chunks = md_chunks + json_chunks
#     seen, unique_chunks = set(), []
#     for c in all_chunks:
#         fp = c["text"][:120]  # first 120 chars as fingerprint
#         if fp not in seen:
#             seen.add(fp)
#             unique_chunks.append(c)

#     # Re-index
#     for i, c in enumerate(unique_chunks):
#         c["chunk_id"] = i

#     print(f"\nTotal unique chunks: {len(unique_chunks)}")

#     # 4. Load model
#     print(f"\nLoading model: {MODEL_NAME}")
#     model = SentenceTransformer(MODEL_NAME)

#     # 5. Embed
#     embeddings = embed_chunks(unique_chunks, model)
#     print(f"Embeddings shape: {embeddings.shape}")

#     # 6. Save
#     chunks_path = OUTPUT_DIR / "chunks.json"
#     emb_path    = OUTPUT_DIR / "embeddings.npy"

#     with open(chunks_path, "w", encoding="utf-8") as f:
#         json.dump(unique_chunks, f, indent=2, ensure_ascii=False)

#     np.save(emb_path, embeddings)

#     print(f"\n✓ Chunks saved    → {chunks_path}")
#     print(f"✓ Embeddings saved → {emb_path}  ({embeddings.shape[0]} vectors × {embeddings.shape[1]} dims)")


# if __name__ == "__main__":
#     main()