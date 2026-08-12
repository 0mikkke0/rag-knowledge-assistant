from search import search_documents
from generator import generate_answer


def run_rag(query, top_k=10):

    # Step 1: Retrieve relevant chunks
    results = search_documents(query, top_k)

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    # Step 2: Build context from retrieved chunks
    context_parts = []

    for document, metadata in zip(documents, metadatas):
        context_parts.append(
            f"Source: {metadata['filename']}\n"
            f"{document}"
        )

    context = "\n\n---\n\n".join(context_parts)

    # Step 3: Generate answer using local Ollama LLM
    answer = generate_answer(query, context)

    return answer, metadatas


if __name__ == "__main__":

    query = input("\nAsk a question about your documents: ")

    answer, sources = run_rag(query)

    print("\n" + "=" * 70)
    print("RAG ANSWER")
    print("=" * 70)
    print(answer)

    print("\n" + "=" * 70)
    print("SOURCES")
    print("=" * 70)

    # Remove duplicate source names
    unique_sources = []

    for source in sources:
        filename = source["filename"]

        if filename not in unique_sources:
            unique_sources.append(filename)

    for filename in unique_sources:
        print(f"- {filename}")