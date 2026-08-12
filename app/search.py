import chromadb
from sentence_transformers import SentenceTransformer


MODEL_NAME = "all-MiniLM-L6-v2"
VECTORSTORE_PATH = "vectorstore"
COLLECTION_NAME = "rag_documents"


# Load embedding model once
model = SentenceTransformer(MODEL_NAME)


def search_documents(query, top_k=5):

    client = chromadb.PersistentClient(
        path=VECTORSTORE_PATH
    )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    # Convert the user's question into an embedding
    query_embedding = model.encode(
        query
    ).tolist()

    # Search the vector database
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    return results


if __name__ == "__main__":

    query = input("Enter your question: ")

    results = search_documents(query)

    print("\nSEARCH RESULTS\n")

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    for i, (document, metadata) in enumerate(
        zip(documents, metadatas)
    ):

        print("=" * 70)
        print(f"RESULT {i + 1}")
        print(f"SOURCE: {metadata['filename']}")
        print()

        print(document)

        print()