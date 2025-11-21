# embed.py
# Generate embeddings for text and image chunks

import os
import json
import torch
from sentence_transformers import SentenceTransformer
from PIL import Image
import clip

CHUNKS_FILE = "processed/chunks.json"
OUTPUT_FILE = "processed/chunks_with_emb.json"

# Load models
text_model = SentenceTransformer("all-MiniLM-L6-v2")
clip_model, clip_preprocess = clip.load("ViT-B/32", device="cpu")


def embed_text(text):
    return text_model.encode([text])[0].tolist()


def embed_image(image_path):
    img = Image.open(image_path).convert("RGB")
    img_input = clip_preprocess(img).unsqueeze(0)
    with torch.no_grad():
        emb = clip_model.encode_image(img_input).numpy()[0]
    return emb.tolist()


def main():
    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    for i, chunk in enumerate(chunks):
        if chunk["type"] == "text":
            chunk["embedding"] = embed_text(chunk["chunk"])
        elif chunk["type"] == "image" and "image_path" in chunk:
            chunk["embedding"] = embed_image(chunk["image_path"])
        if i % 10 == 0:
            print(f"Processed {i+1}/{len(chunks)} chunks")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=4)

    print(f"Saved {len(chunks)} chunks with embeddings to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()