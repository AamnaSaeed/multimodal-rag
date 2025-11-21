# evaluate.py
# Evaluation for retrieval (Precision@K) and generation (BLEU/ROUGE)

import json
import numpy as np
from datasets import load_metric
from sentence_transformers import SentenceTransformer
from retrieve_generate import embed_text, generate_answer, retrieve

# -----------------------
# Load Test Queries
# -----------------------
TEST_FILE = "evaluation/test_queries.json"
with open(TEST_FILE, "r", encoding="utf-8") as f:
    test_queries = json.load(f)

# BLEU and ROUGE
bleu = load_metric("bleu")
rouge = load_metric("rouge")

# -----------------------
# Precision@K
# -----------------------
def precision_at_k(retrieved_ids, relevant_ids, k):
    retrieved_top_k = retrieved_ids[:k]
    hits = len(set(retrieved_top_k) & set(relevant_ids))
    return hits / k

# -----------------------
# MAIN EVALUATION
# -----------------------
def evaluate(top_k=5):
    bleu_predictions = []
    bleu_references = []

    rouge_predictions = []
    rouge_references = []

    precision_scores = []

    for q in test_queries:
        question = q["query"]
        relevant = q.get("relevant_chunks", [])
        expected_answer = q.get("expected_answer", "")

        # Retrieve & generate
        answer, retrieved = generate_answer(question, top_k=top_k)

        # --- Precision@K ---
        retrieved_ids = [item["metadata"]["id"] for item in retrieved]
        p_at_k = precision_at_k(retrieved_ids, relevant, top_k)
        precision_scores.append(p_at_k)

        # --- BLEU/ROUGE ---
        bleu_predictions.append(answer.split())
        bleu_references.append([expected_answer.split()])

        rouge_predictions.append(answer)
        rouge_references.append(expected_answer)

    # Compute BLEU
    bleu_score = bleu.compute(predictions=bleu_predictions, references=bleu_references)

    # Compute ROUGE
    rouge_score = rouge.compute(predictions=rouge_predictions, references=rouge_references)

    # Compute P@K
    mean_precision = float(np.mean(precision_scores))

    print("=== Evaluation Results ===")
    print(f"Precision@{top_k}: {mean_precision:.4f}")
    print("BLEU:", bleu_score)
    print("ROUGE:", rouge_score)


if __name__ == "__main__":
    evaluate(top_k=5)