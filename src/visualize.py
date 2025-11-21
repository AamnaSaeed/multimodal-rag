# visualize.py
# Visualize embeddings using t-SNE or PCA

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

CHUNKS_FILE = "processed/chunks_with_emb.json"
OUTPUT_IMG = "processed/embedding_tsne.png"


def main():
    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    embeddings = [chunk["embedding"] for chunk in chunks if "embedding" in chunk]
    embeddings = np.array(embeddings)

    # Use t-SNE
    tsne = TSNE(n_components=2, random_state=42)
    embeddings_2d = tsne.fit_transform(embeddings)

    # Plot
    plt.figure(figsize=(10, 8))
    plt.scatter(embeddings_2d[:,0], embeddings_2d[:,1], s=20, alpha=0.7)
    plt.title("t-SNE Visualization of Chunk Embeddings")
    plt.savefig(OUTPUT_IMG)
    plt.show()
    print(f"Saved t-SNE plot to {OUTPUT_IMG}")


if __name__ == "__main__":
    main()