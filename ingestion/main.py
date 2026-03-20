import json
import re
import sys
import numpy as np
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

from docling.document_converter import DocumentConverter
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import PdfFormatOption
from docling.datamodel.document import ConversionStatus
from sentence_transformers import SentenceTransformer
import chromadb
import pypdfium2 as pdfium

# ─── CONFIG ───────────────────────────────────────────────────────────────────

MODEL_NAME  = "BAAI/bge-m3"
CHROMA_BASE = "../embeddings/embeddings_output/chroma_db"   # all DBs live here
CHUNK_SIZE  = 512
CHUNK_OVERLAP = 64
BATCH_SIZE  = 32

# ─── STEP 1: CONVERT PDF ──────────────────────────────────────────────────────

def convert_pdf(input_path: str) -> tuple[str, list]:
    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr                                   = False
    pipeline_options.do_table_structure                       = True
    pipeline_options.table_structure_options.do_cell_matching = False
    pipeline_options.images_scale                             = 1.0
    pipeline_options.generate_page_images                     = False
    pipeline_options.generate_picture_images                  = False

    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
    )

    pdf   = pdfium.PdfDocument(input_path)
    total = len(pdf)
    pdf.close()
    print(f"Total pages: {total}")

    all_markdown, all_tables = [], []

    for start in range(0, total, 10):
        end = min(start + 10, total)
        print(f"  Converting pages {start+1}–{end}...")
        try:
            result = converter.convert(input_path, page_range=(start, end - 1))
            if result.status in (ConversionStatus.SUCCESS, ConversionStatus.PARTIAL_SUCCESS):
                doc = result.document
                all_markdown.append(doc.export_to_markdown())
                all_tables.extend(doc.export_to_dict().get("tables", []))
        except Exception as e:
            print(f"  ✗ Pages {start+1}-{end} failed: {e}")
            for p in range(start, end):
                try:
                    r = converter.convert(input_path, page_range=(p, p))
                    if r.status in (ConversionStatus.SUCCESS, ConversionStatus.PARTIAL_SUCCESS):
                        all_markdown.append(r.document.export_to_markdown())
                except Exception:
                    print(f"    ✗ Page {p+1} skipped")

    return "\n\n".join(all_markdown), all_tables


# ─── STEP 2: CHUNK ────────────────────────────────────────────────────────────

def chunk_text(text: str, source_name: str) -> list[dict]:
    text       = re.sub(r'\n{3,}', '\n\n', text.strip())
    paragraphs = text.split('\n\n')
    chunks, current_chunk, current_len, idx = [], [], 0, 0

    for para in paragraphs:
        para     = para.strip()
        para_len = len(para) // 4
        if not para:
            continue

        if para_len > CHUNK_SIZE:
            for sent in re.split(r'(?<=[.!?])\s+', para):
                sent_len = len(sent) // 4
                if current_len + sent_len > CHUNK_SIZE and current_chunk:
                    chunks.append({"chunk_id": idx, "text": ' '.join(current_chunk), "source": source_name})
                    idx += 1
                    current_chunk = current_chunk[-(CHUNK_OVERLAP // 10):]
                    current_len   = sum(len(s) // 4 for s in current_chunk)
                current_chunk.append(sent)
                current_len += sent_len
        else:
            if current_len + para_len > CHUNK_SIZE and current_chunk:
                chunks.append({"chunk_id": idx, "text": '\n\n'.join(current_chunk), "source": source_name})
                idx += 1
                current_chunk = current_chunk[-(CHUNK_OVERLAP // 10):]
                current_len   = sum(len(p) // 4 for p in current_chunk)
            current_chunk.append(para)
            current_len += para_len

    if current_chunk:
        chunks.append({"chunk_id": idx, "text": '\n\n'.join(current_chunk), "source": source_name})

    return chunks


def chunk_tables(tables: list, source_name: str) -> list[dict]:
    chunks = []
    for i, table in enumerate(tables):
        try:
            grid = table.get("data", {}).get("grid", [])
            rows = [" | ".join(cell.get("text", "").strip() for cell in row) for row in grid]
            text = "\n".join(rows).strip()
            if text:
                chunks.append({"chunk_id": f"table_{i}", "text": text, "source": f"{source_name}_table"})
        except Exception:
            continue
    return chunks


# ─── STEP 3: EMBED ────────────────────────────────────────────────────────────

def embed_chunks(chunks: list[dict], model: SentenceTransformer) -> np.ndarray:
    all_embs = []
    texts    = [f"Represent this document for retrieval: {c['text']}" for c in chunks]
    for i in tqdm(range(0, len(texts), BATCH_SIZE), desc="Embedding"):
        embs = model.encode(texts[i:i+BATCH_SIZE], normalize_embeddings=True, show_progress_bar=False)
        all_embs.append(embs)
    return np.vstack(all_embs)


# ─── STEP 4: STORE ────────────────────────────────────────────────────────────

def store(chunks: list[dict], embeddings: np.ndarray, source_name: str, collection_name: str):
    # Each PDF gets its own subfolder inside chroma_db/
    db_path = str(Path(CHROMA_BASE) / collection_name)
    Path(db_path).mkdir(parents=True, exist_ok=True)

    client     = chromadb.PersistentClient(path=db_path)
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={
            "hnsw:space" : "cosine",
            "source_file": source_name,
            "created_at" : datetime.now().isoformat(),
        }
    )

    for i in range(0, len(chunks), 500):
        batch = chunks[i:i+500]
        embs  = embeddings[i:i+500]
        collection.upsert(
            ids        = [f"{source_name}__{c['chunk_id']}" for c in batch],
            embeddings = embs.tolist(),
            documents  = [c["text"] for c in batch],
            metadatas  = [{"source": c["source"], "file": source_name} for c in batch],
        )

    print(f"✓ Stored {len(chunks)} chunks → {db_path}")
    print(f"  Collection total vectors: {collection.count()}")


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print("Usage: uv run ingest.py <path_to_pdf>")
        sys.exit(1)

    pdf_path    = sys.argv[1]
    source_name = Path(pdf_path).stem                           # e.g. "regulations_UG_corrected"
    date_str    = datetime.now().strftime("%Y%m%d")             # e.g. "20260310"

    # Collection name: <pdf_name>__<date>  e.g. "regulations_UG_corrected__20260310"
    # Chroma collection names must be 3–63 chars, alphanumeric + underscores/hyphens only
    safe_name       = re.sub(r'[^a-zA-Z0-9_-]', '_', source_name)[:50]
    collection_name = f"{safe_name}__{date_str}"

    print(f"\n── Ingesting: {pdf_path}")
    print(f"── Collection: {collection_name}\n")

    print("[1/4] Converting PDF...")
    markdown, tables = convert_pdf(pdf_path)

    print("\n[2/4] Chunking...")
    chunks = chunk_text(markdown, source_name) + chunk_tables(tables, source_name)
    seen, unique = set(), []
    for c in chunks:
        fp = c["text"][:120]
        if fp not in seen:
            seen.add(fp)
            unique.append(c)
    print(f"  → {len(unique)} unique chunks")

    print("\n[3/4] Embedding...")
    model      = SentenceTransformer(MODEL_NAME)
    embeddings = embed_chunks(unique, model)

    print("\n[4/4] Storing in ChromaDB...")
    store(unique, embeddings, source_name, collection_name)

    print(f"\n✓ Done. Collection name to use in retriever: '{collection_name}'\n")


if __name__ == "__main__":
    main()
