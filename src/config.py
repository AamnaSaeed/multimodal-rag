# config.py
# Central configuration file for Multimodal RAG system

import os

# Paths
DATA_DIR = os.getenv("DATA_DIR", "data")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "processed")
CHUNKS_FILE = os.path.join(OUTPUT_DIR, "chunks.json")
CHUNKS_EMB_FILE = os.path.join(OUTPUT_DIR, "chunks_with_emb.json")
FAISS_INDEX_FILE = os.path.join(OUTPUT_DIR, "faiss.index")
META_FILE = os.path.join(OUTPUT_DIR, "meta.json")
IMAGE_DIR = os.path.join(OUTPUT_DIR, "images")

# Chunking
CHUNK_SIZE = 500  # characters per chunk

# Embedding models
TEXT_EMB_MODEL = os.getenv("TEXT_EMB_MODEL", "all-MiniLM-L6-v2")
IMAGE_EMB_MODEL = os.getenv("IMAGE_EMB_MODEL", "ViT-B/32")

# LLM / OpenAI
USE_OPENAI = os.getenv("USE_OPENAI", "false").lower() == "true"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", None)

# FAISS
FAISS_INDEX_TYPE = os.getenv("FAISS_INDEX_TYPE", "FlatL2")  # can change to HNSW etc.

# Retrieval
TOP_K_DEFAULT = 5
