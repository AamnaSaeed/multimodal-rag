import os
import pytesseract
from PIL import Image

# Configure Tesseract path if needed
# pytesseract.pytesseract.tesseract_cmd = r"C:\\Program Files\\Tesseract-OCR\\tesseract.exe"


def extract_text_from_image(image_path: str) -> str:
    """
    Extract text from an image using Tesseract OCR.
    """
    try:
        img = Image.open(image_path)
        text = pytesseract.image_to_string(img)
        return text.strip()
    except Exception as e:
        print(f"[ERROR] Failed OCR on {image_path}: {e}")
        return ""


def process_image_directory(input_dir: str, output_dir: str):
    """
    Perform OCR on all images inside a directory.
    Save each extracted text file with the same base filename.
    """
    os.makedirs(output_dir, exist_ok=True)

    for filename in os.listdir(input_dir):
        if filename.lower().endswith((".png", ".jpg", ".jpeg", ".tiff")):
            image_path = os.path.join(input_dir, filename)
            text = extract_text_from_image(image_path)

            output_path = os.path.join(output_dir, filename + ".txt")
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(text)

            print(f"[OCR] Extracted text from {filename} -> saved to {output_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="OCR processor for images.")
    parser.add_argument("--input_dir", required=True, help="Folder containing images.")
    parser.add_argument("--output_dir", required=True, help="Folder to save extracted text.")

    args = parser.parse_args()
    process_image_directory(args.input_dir, args.output_dir)
