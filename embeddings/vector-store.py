import argparse
import json
import numpy as np
import chromadb
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
CHUNKS_FILE = "embeddings_output/chunks.json"
EMBEDDINGS_FILE = "embeddings_output/embeddings.npy"
CHROMA_DIR = "embeddings_output/chroma_db"
COLLECTION_NAME = "regulations_ug"
BATCH_SIZE = 500

# ─────────────────────────────────────────────────────────────────────────────
# VALIDATION
# ─────────────────────────────────────────────────────────────────────────────
def validate_chunk(chunk):
    for field in ["chunk_id", "text", "source", "category"]:
        if field not in chunk: raise ValueError(f"Missing required field: {field}")
    if not chunk["text"].strip(): raise ValueError("Empty chunk text found.")

# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main(chunks_file: str = CHUNKS_FILE, embeddings_file: str = EMBEDDINGS_FILE, chroma_dir: str = CHROMA_DIR, collection_name: str = COLLECTION_NAME, batch_size: int = BATCH_SIZE):
    chunks_path, embeddings_path, chroma_path = Path(chunks_file), Path(embeddings_file), Path(chroma_dir)

    if not chunks_path.exists(): raise FileNotFoundError(f"Chunks file not found: {chunks_path}")
    if not embeddings_path.exists(): raise FileNotFoundError(f"Embeddings file not found: {embeddings_path}")
    chroma_path.mkdir(parents=True, exist_ok=True)

    print(f"Loading chunks and embeddings from {chunks_path} / {embeddings_path}...")
    with open(chunks_path, "r", encoding="utf-8") as f: chunks = json.load(f)
    embeddings = np.load(embeddings_path)

    print(f"  → {len(chunks)} chunks \n  → Embeddings shape: {embeddings.shape}")
    if len(chunks) != len(embeddings): raise ValueError("Mismatch between chunks and embeddings.")
    for chunk in chunks: validate_chunk(chunk)
    print("✓ Validation passed")

    print(f"\nInitializing ChromaDB at: {CHROMA_DIR}")
    client = chromadb.PersistentClient(path=str(chroma_path))
    
    # Auto-detect collection name based on the first chunk's category
    detected_category = chunks[0]["category"].lower()
    dynamic_collection_name = f"regulation_{detected_category}"
    existing = [c.name for c in client.list_collections()]

    if dynamic_collection_name in existing:
        client.delete_collection(dynamic_collection_name)
        print(f"✓ Deleted old collection: {dynamic_collection_name}")

    collection = client.create_collection(name=dynamic_collection_name, metadata={"hnsw:space": "cosine"})
    print(f"✓ Created collection: {dynamic_collection_name}")

    total = len(chunks)
    print(f"\nInserting {total} vectors...")
    for i in range(0, total, batch_size):
        batch_chunks = chunks[i : i + batch_size]
        batch_embs = embeddings[i : i + batch_size]

        collection.upsert(
            ids=[str(c["chunk_id"]) for c in batch_chunks],
            embeddings=batch_embs.tolist(),
            documents=[c["text"] for c in batch_chunks],
            metadatas=[{
                "source": c.get("source", ""),
                "chunk_id": str(c.get("chunk_id", "")),
                "heading": c.get("heading", "General"),
                "chunk_type": c.get("chunk_type", "regulation"),
                "category": c.get("category", "UG")
            } for c in batch_chunks],
        )
        print(f"  ✓ Batch {i // batch_size + 1} inserted ({min(i + batch_size, total)}/{total})")

    print(f"\n✓ Collection now holds {collection.count()} vectors")
    print(f"✓ ChromaDB persisted at: {chroma_path}")

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks-file", default=CHUNKS_FILE)
    parser.add_argument("--embeddings-file", default=EMBEDDINGS_FILE)
    parser.add_argument("--chroma-dir", default=CHROMA_DIR)
    parser.add_argument("--collection-name", default=COLLECTION_NAME)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    main(chunks_file=args.chunks_file, embeddings_file=args.embeddings_file, chroma_dir=args.chroma_dir, collection_name=args.collection_name, batch_size=args.batch_size)

# import json
# import numpy as np
# from pathlib import Path
# import chromadb

# # ─── CONFIG ───────────────────────────────────────────────────────────────────

# CHUNKS_FILE    = "embeddings_output/chunks.json"
# EMBEDDINGS_FILE = "embeddings_output/embeddings.npy"
# CHROMA_DIR     = "embeddings_output/chroma_db"   # persisted to disk here
# COLLECTION_NAME = "regulations_ug"

# # ─── MAIN ─────────────────────────────────────────────────────────────────────

# def main():
#     # 1. Load chunks and embeddings
#     print("Loading chunks and embeddings...")
#     with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
#         chunks = json.load(f)

#     embeddings = np.load(EMBEDDINGS_FILE)
#     print(f"  → {len(chunks)} chunks, embeddings shape: {embeddings.shape}")

#     assert len(chunks) == len(embeddings), "Mismatch between chunks and embeddings count!"

#     # 2. Init persistent ChromaDB client
#     print(f"\nInitializing ChromaDB at: {CHROMA_DIR}")
#     client = chromadb.PersistentClient(path=CHROMA_DIR)

#     # Delete collection if it already exists (clean re-run)
#     existing = [c.name for c in client.list_collections()]
#     if COLLECTION_NAME in existing:
#         client.delete_collection(COLLECTION_NAME)
#         print(f"  → Deleted existing collection '{COLLECTION_NAME}'")

#     collection = client.create_collection(
#         name=COLLECTION_NAME,
#         metadata={"hnsw:space": "cosine"}   # cosine similarity for BGE embeddings
#     )

#     # 3. Upsert in batches (ChromaDB recommends < 5000 per batch)
#     BATCH_SIZE = 500
#     total = len(chunks)

#     print(f"\nInserting {total} vectors into ChromaDB...")
#     for i in range(0, total, BATCH_SIZE):
#         batch_chunks = chunks[i : i + BATCH_SIZE]
#         batch_embs   = embeddings[i : i + BATCH_SIZE]

#         collection.upsert(
#             ids        = [str(c["chunk_id"]) for c in batch_chunks],
#             embeddings = batch_embs.tolist(),
#             documents  = [c["text"] for c in batch_chunks],
#             metadatas  = [{"source": c["source"], "chunk_id": c["chunk_id"]} for c in batch_chunks],
#         )
#         print(f"  ✓ Inserted batch {i // BATCH_SIZE + 1} ({min(i + BATCH_SIZE, total)}/{total})")

#     # 4. Verify
#     count = collection.count()
#     print(f"\n✓ Collection '{COLLECTION_NAME}' now holds {count} vectors")
#     print(f"✓ ChromaDB persisted at: {CHROMA_DIR}")

#     # 5. Quick sanity check — query with first chunk
#     print("\nRunning sanity check query...")
#     test_emb = embeddings[0].tolist()
#     results = collection.query(query_embeddings=[test_emb], n_results=3)
#     print("  Top 3 results for chunk[0]:")
#     for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
#         print(f"    [{meta['source']}] {doc[:80]}...")


# if __name__ == "__main__":
#     main()