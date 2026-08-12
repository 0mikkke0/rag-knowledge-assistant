from pathlib import Path
from pypdf import PdfReader
import re


DOCUMENTS_DIR = Path("data/documents")


def clean_text(text):
    # Normalize line breaks
    text = text.replace("\n", " ")

    # Remove excessive whitespace
    text = re.sub(r"\s+", " ", text)

    # Fix spaces before punctuation
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)

    return text.strip()


def load_pdfs():
    documents = []

    for pdf_path in DOCUMENTS_DIR.glob("*.pdf"):
        reader = PdfReader(pdf_path)

        text = ""

        for page in reader.pages:
            page_text = page.extract_text()

            if page_text:
                text += page_text + " "

        text = clean_text(text)

        documents.append({
            "filename": pdf_path.name,
            "text": text
        })

    return documents


if __name__ == "__main__":
    documents = load_pdfs()

    print(f"Found {len(documents)} PDF files.\n")

    for document in documents:
        print("=" * 60)
        print(f"FILE: {document['filename']}")
        print("=" * 60)
        print(document["text"][:2000])
        print("\n")