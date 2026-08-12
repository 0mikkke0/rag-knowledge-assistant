from sentence_transformers import SentenceTransformer
import chromadb

from chunking import create_chunks
from ingestion import load_pdfs


MODEL_NAME = "all-MiniLM-L6-v2"
VECTORSTORE_PATH = "vectorstore"
COLLECTION_NAME = "rag_documents"


def create_vector_database(chunks):

    print("Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Connecting to ChromaDB...")

    chroma_client = chromadb.PersistentClient(
        path=VECTORSTORE_PATH
    )

    # Remove the old collection so we rebuild the database cleanly
    try:
        chroma_client.delete_collection(
            name=COLLECTION_NAME
        )
        print("Old vector collection deleted.")
    except Exception:
        print("No existing vector collection found.")

    # Create a fresh collection
    collection = chroma_client.create_collection(
        name=COLLECTION_NAME
    )

    # Extract chunk text
    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    print(f"\nCreating embeddings for {len(texts)} chunks...")

    # Convert chunks into vector embeddings
    embeddings = model.encode(
        texts,
        show_progress_bar=True
    ).tolist()

    # Create unique IDs
    ids = [
        f"chunk_{i}"
        for i in range(len(chunks))
    ]

    # Store source information
    metadatas = [
        {
            "filename": chunk["filename"]
        }
        for chunk in chunks
    ]

    # Store everything in ChromaDB
    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print(
        f"\nStored {len(chunks)} chunks in ChromaDB."
    )


if __name__ == "__main__":

    print("Loading PDFs...")

    documents = load_pdfs()

    print(
        f"Found {len(documents)} PDF files."
    )

    print("\nCreating chunks...")

    chunks = create_chunks(documents)

    print(
        f"Created {len(chunks)} chunks."
    )

    create_vector_database(chunks)