import json
import numpy as np
from pathlib import Path
import chromadb

# ─── CONFIG ───────────────────────────────────────────────────────────────────

CHUNKS_FILE    = "embeddings_output/chunks.json"
EMBEDDINGS_FILE = "embeddings_output/embeddings.npy"
CHROMA_DIR     = "embeddings_output/chroma_db"   # persisted to disk here
COLLECTION_NAME = "regulations_ug"

# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    # 1. Load chunks and embeddings
    print("Loading chunks and embeddings...")
    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    embeddings = np.load(EMBEDDINGS_FILE)
    print(f"  → {len(chunks)} chunks, embeddings shape: {embeddings.shape}")

    assert len(chunks) == len(embeddings), "Mismatch between chunks and embeddings count!"

    # 2. Init persistent ChromaDB client
    print(f"\nInitializing ChromaDB at: {CHROMA_DIR}")
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # Delete collection if it already exists (clean re-run)
    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing:
        client.delete_collection(COLLECTION_NAME)
        print(f"  → Deleted existing collection '{COLLECTION_NAME}'")

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}   # cosine similarity for BGE embeddings
    )

    # 3. Upsert in batches (ChromaDB recommends < 5000 per batch)
    BATCH_SIZE = 500
    total = len(chunks)

    print(f"\nInserting {total} vectors into ChromaDB...")
    for i in range(0, total, BATCH_SIZE):
        batch_chunks = chunks[i : i + BATCH_SIZE]
        batch_embs   = embeddings[i : i + BATCH_SIZE]

        collection.upsert(
            ids        = [str(c["chunk_id"]) for c in batch_chunks],
            embeddings = batch_embs.tolist(),
            documents  = [c["text"] for c in batch_chunks],
            metadatas  = [{"source": c["source"], "chunk_id": c["chunk_id"]} for c in batch_chunks],
        )
        print(f"  ✓ Inserted batch {i // BATCH_SIZE + 1} ({min(i + BATCH_SIZE, total)}/{total})")

    # 4. Verify
    count = collection.count()
    print(f"\n✓ Collection '{COLLECTION_NAME}' now holds {count} vectors")
    print(f"✓ ChromaDB persisted at: {CHROMA_DIR}")

    # 5. Quick sanity check — query with first chunk
    print("\nRunning sanity check query...")
    test_emb = embeddings[0].tolist()
    results = collection.query(query_embeddings=[test_emb], n_results=3)
    print("  Top 3 results for chunk[0]:")
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        print(f"    [{meta['source']}] {doc[:80]}...")


if __name__ == "__main__":
    main()