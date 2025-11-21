# ingest.py
# Extract text + images from PDFs, chunk them, and save metadata

import os
import json
import fitz  # PyMuPDF
from pdf2image import convert_from_path

DATA_DIR = "data"
OUTPUT_DIR = "processed"
IMG_DIR = os.path.join(OUTPUT_DIR, "images")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(IMG_DIR, exist_ok=True)

CHUNK_SIZE = 500  # characters per chunk


def chunk_text(text, chunk_size=CHUNK_SIZE):
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunks.append(text[i : i + chunk_size])
    return chunks


def extract_from_pdf(pdf_path, doc_id):
    doc = fitz.open(pdf_path)
    all_chunks = []
    image_count = 0

    # --- Extract text
    for page_num, page in enumerate(doc):
        text = page.get_text()
        text_chunks = chunk_text(text)

        for t in text_chunks:
            all_chunks.append({
                "type": "text",
                "chunk": t,
                "doc_id": doc_id,
                "page": page_num
            })

    # --- Extract images
    pages_img = convert_from_path(pdf_path)
    for idx, img in enumerate(pages_img):
        img_path = os.path.join(IMG_DIR, f"{doc_id}_page{idx}.png")
        img.save(img_path, "PNG")

        all_chunks.append({
            "type": "image",
            "chunk": f"Image extracted from document {doc_id}, page {idx}",
            "image_path": img_path,
            "doc_id": doc_id,
            "page": idx
        })
        image_count += 1

    return all_chunks


def main():
    all_data = []
    pdf_files = [f for f in os.listdir(DATA_DIR) if f.endswith(".pdf")]

    for i, pdf in enumerate(pdf_files):
        pdf_path = os.path.join(DATA_DIR, pdf)
        print(f"Extracting from {pdf_path}...")
        file_chunks = extract_from_pdf(pdf_path, doc_id=i)
        all_data.extend(file_chunks)

    # Save results
    with open(os.path.join(OUTPUT_DIR, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(all_data, f, indent=4)

    print(f"Saved {len(all_data)} chunks to processed/chunks.json")


if __name__ == "__main__":
    main()