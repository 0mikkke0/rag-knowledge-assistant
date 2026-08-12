from ingestion import load_pdfs
from langchain_text_splitters import RecursiveCharacterTextSplitter


def create_chunks(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    all_chunks = []

    for document in documents:
        chunks = splitter.split_text(document["text"])

        for chunk in chunks:
            all_chunks.append({
                "filename": document["filename"],
                "text": chunk
            })

    return all_chunks


if __name__ == "__main__":
    documents = load_pdfs()
    chunks = create_chunks(documents)

    print(f"Total chunks created: {len(chunks)}\n")

    for i, chunk in enumerate(chunks[:5]):
        print("=" * 60)
        print(f"CHUNK {i + 1}")
        print(f"SOURCE: {chunk['filename']}")
        print(chunk["text"][:500])
        print("=" * 60)