# indexer.py
# Build FAISS index from chunk embeddings

import os
import json
import numpy as np
import faiss

CHUNKS_FILE = "processed/chunks_with_emb.json"
INDEX_FILE = "processed/faiss.index"
META_FILE = "processed/meta.json"


def build_faiss_index():
    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    # Collect embeddings
    embeddings = []
    metadata = {}

    for idx, chunk in enumerate(chunks):
        emb = np.array(chunk["embedding"]).astype('float32')
        embeddings.append(emb)
        # Save metadata for retrieval
        metadata[idx] = {
            "chunk": chunk["chunk"],
            "doc_id": chunk.get("doc_id", -1),
            "page": chunk.get("page", -1),
        }
        if "image_path" in chunk:
            metadata[idx]["image_path"] = chunk["image_path"]

    embeddings = np.vstack(embeddings)
    dim = embeddings.shape[1]

    # Build FAISS index
    index = faiss.IndexFlatL2(dim)  # L2 distance
    index.add(embeddings)

    os.makedirs(os.path.dirname(INDEX_FILE), exist_ok=True)

    faiss.write_index(index, INDEX_FILE)
    with open(META_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    print(f"FAISS index with {len(embeddings)} vectors saved to {INDEX_FILE}")
    print(f"Metadata saved to {META_FILE}")


if __name__ == "__main__":
    build_faiss_index()