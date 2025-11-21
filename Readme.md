# Multimodal Retrieval-Augmented Generation (RAG) System

This repository contains a complete implementation of a **Multimodal RAG system** capable of handling both textual and image-based queries from PDF documents. It extracts, processes, embeds, stores, and retrieves document information to generate contextually relevant answers using LLMs.

---

## **Table of Contents**

1. [Project Overview](#project-overview)
2. [Folder Structure](#folder-structure)
3. [Installation](#installation)
4. [Pipeline Overview](#pipeline-overview)
5. [Running the System](#running-the-system)
6. [Evaluation and Visualization](#evaluation-and-visualization)
7. [Prompt Engineering and CoT](#prompt-engineering-and-cot)
8. [Docker Deployment](#docker-deployment)
9. [References](#references)

---

## **Project Overview**

The system is designed to process three PDFs containing financial and visual data (charts, bar graphs, tables), generate embeddings, perform semantic search, and use retrieved information to answer natural language queries via an LLM. Advanced prompting strategies such as Chain-of-Thought (CoT) reasoning and few-shot examples are integrated to improve response quality.

---

## **Folder Structure**

```
project_root/
│
├── data/                # Original PDF files
├── processed/           # Processed chunks, embeddings, FAISS index, OCR results
├── src/                 # Python scripts
│   ├── ingest.py        # PDF parsing and chunking
│   ├── ocr.py           # OCR for images
│   ├── embed.py         # Generate embeddings
│   ├── indexer.py       # Build FAISS vector index
│   ├── retrieve_generate.py  # Retrieval + LLM generation (CoT + few-shot)
│   ├── app_streamlit.py # Streamlit UI
│   ├── evaluate.py      # Evaluation metrics (Precision@K, BLEU, ROUGE)
│   ├── visualize.py     # Embedding visualization
│   ├── utils.py         # Utility functions
│   └── config.py        # Configuration file
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## **Installation**

1. Clone the repository:

```bash
git clone https://github.com/your-username/multimodal-rag.git
cd multimodal-rag
```

2. Create a virtual environment and install dependencies:

```bash
python -m venv venv
source venv/bin/activate  # Linux/macOS
.\venv\Scripts\activate  # Windows
pip install --upgrade pip
pip install -r requirements.txt
```

3. Place your PDF files in the `data/` folder.

---

## **Pipeline Overview**

The system executes the following steps:

1. **Ingest PDFs (`ingest.py`)**

   * Extracts textual content, tables, and images.
   * Stores each chunk with metadata (doc_id, page, chunk type).

2. **OCR for Images (`ocr.py`)**

   * Extracts text from charts, plots, and figures.
   * Saves OCR text for embedding.

3. **Generate Embeddings (`embed.py`)**

   * Text chunks: Sentence-BERT (`all-MiniLM-L6-v2`).
   * Image chunks: CLIP (`ViT-B/32`).

4. **Build Vector Index (`indexer.py`)**

   * Stores embeddings in FAISS.
   * Saves metadata for retrieval.

5. **Semantic Search + LLM Generation (`retrieve_generate.py`)**

   * Retrieve top-K relevant chunks based on query embedding.
   * Construct prompt with retrieved context, CoT reasoning, and few-shot examples.
   * Generate answer using OpenAI GPT-4/GPT-4o or a local fallback.

6. **User Interface (`app_streamlit.py`)**

   * Text input for queries.
   * Image upload for visual queries.
   * Display retrieved chunks and final LLM answer.

7. **Evaluation (`evaluate.py`)**

   * Compute Precision@K, BLEU, ROUGE for retrieval and generation quality.

8. **Visualization (`visualize.py`)**

   * t-SNE or PCA plot of embeddings.

---

## **Running the System**

1. Ingest PDFs:

```bash
python src/ingest.py
```

2. Run OCR on images:

```bash
python src/ocr.py --input_dir processed/images --output_dir processed/ocr_text
```

3. Generate embeddings:

```bash
python src/embed.py
```

4. Build FAISS index:

```bash
python src/indexer.py
```

5. Launch Streamlit interface:

```bash
streamlit run src/app_streamlit.py
```

6. Evaluate retrieval and generation (optional):

```bash
python src/evaluate.py
```

7. Visualize embeddings (optional):

```bash
python src/visualize.py
```

---

## **Prompt Engineering and CoT**

* `retrieve_generate.py` includes:

  * Chain-of-Thought (CoT) instructions for step-by-step reasoning.
  * Few-shot examples to improve LLM answer quality.
* Example snippet in prompt:

```
Question: What are the main revenue sources?
Answer: Step 1: Identify all revenue categories...
Step 2: Summarize financial figures...
Final Answer: ...
```

* CoT + few-shot prompts are fully integrated into LLM generation.

---

## **Docker Deployment**

1. Build Docker image:

```bash
docker build -t multimodal-rag .
```

2. Run container:

```bash
docker run -p 8501:8501 multimodal-rag
```

3. Access UI at `http://localhost:8501`

---

