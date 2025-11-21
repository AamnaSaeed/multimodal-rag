# retrieve_generate.py
# Retrieval + generation with Chain-of-Thought (CoT) and few-shot prompting

import json
import numpy as np
import faiss
import os
from sentence_transformers import SentenceTransformer
from PIL import Image
import torch

# -----------------------------
# CONFIG
# -----------------------------
USE_OPENAI = os.getenv("USE_OPENAI", "false").lower() == "true"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", None)

# -----------------------------
# LOAD MODELS
# -----------------------------
text_model = SentenceTransformer("all-MiniLM-L6-v2")
import clip
clip_model, clip_preprocess = clip.load("ViT-B/32", device="cpu")

# -----------------------------
# EMBEDDING FUNCTIONS
# -----------------------------
def embed_text(query: str):
    return text_model.encode([query])[0]

def embed_image(image_path: str):
    img = Image.open(image_path).convert("RGB")
    img = clip_preprocess(img).unsqueeze(0)
    with torch.no_grad():
        emb = clip_model.encode_image(img).numpy()[0]
    return emb

# -----------------------------
# LOAD FAISS + METADATA
# -----------------------------
INDEX_PATH = "processed/faiss.index"
META_PATH = "processed/meta.json"

faiss_index = faiss.read_index(INDEX_PATH)
with open(META_PATH, "r", encoding="utf-8") as f:
    metadata = json.load(f)

# -----------------------------
# RETRIEVAL FUNCTION
# -----------------------------
def retrieve(query_embedding, top_k=5):
    query_embedding = np.array(query_embedding).astype("float32")
    D, I = faiss_index.search(np.array([query_embedding]), top_k)
    results = []
    for idx, score in zip(I[0], D[0]):
        if idx == -1:
            continue
        results.append({"score": float(score), "metadata": metadata[str(idx)]})
    return results

# -----------------------------
# FEW-SHOT EXAMPLES
# -----------------------------
few_shot_examples = """
Example 1:
Question: What are the main revenue sources?
Answer: Step 1: Identify all revenue categories in the document.
Step 2: Summarize the financial figures for each category.
Final Answer: The main revenue sources are Product A and Product B.

Example 2:
Question: Summarize the bar chart trends.
Answer: Step 1: Examine the chart for trends over time.
Step 2: Note increases or decreases in the bars.
Final Answer: The chart shows sales increased steadily from Q1 to Q4.
"""

# -----------------------------
# LLM GENERATION
# -----------------------------
def local_generate(prompt):
    return "[LOCAL LLM RESPONSE] " + prompt[:300]

def openai_generate(prompt):
    from openai import OpenAI
    client = OpenAI(api_key=OPENAI_API_KEY)
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=500
    )
    return resp.choices[0].message["content"]

# -----------------------------
# MAIN PIPELINE FUNCTION
# -----------------------------
def generate_answer(user_input, query_type="text", image_path=None, top_k=5):
    # Embed query
    if query_type == "text":
        query_emb = embed_text(user_input)
    else:
        query_emb = embed_image(image_path)

    # Retrieve top-K chunks
    retrieved = retrieve(query_emb, top_k=top_k)

    # Build context from retrieved chunks
    context = "\n".join([
        f"[Chunk {i}] Score={res['score']}: {res['metadata']['chunk']}"
        for i, res in enumerate(retrieved)
    ])

    # Construct prompt with CoT and few-shot examples
    final_prompt = f"""
You are a financial data assistant. Use the retrieved context to answer the question below.
Follow step-by-step reasoning (Chain-of-Thought) before giving the final answer.

Context:
{context}

Few-Shot Examples:
{few_shot_examples}

Question: {user_input}
Answer (step-by-step reasoning first, then final answer):
"""

    # Generate answer using LLM
    if USE_OPENAI and OPENAI_API_KEY:
        answer = openai_generate(final_prompt)
    else:
        answer = local_generate(final_prompt)

    return answer, retrieved

# -----------------------------
# TEST
# -----------------------------
if __name__ == "__main__":
    print("Testing retrieval + LLM with CoT and few-shot examples...")
    answer, retrieved_chunks = generate_answer("What are the main revenue sources?")
    print(answer)
    print(retrieved_chunks[:2])