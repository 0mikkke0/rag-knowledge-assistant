from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

try:  # Streamlit runs app.py with the app/ directory on sys.path.
    from generator import generate_answer
    from search import search_documents
except ModuleNotFoundError:  # Also support imports such as app.agentic_rag in tests.
    from .generator import generate_answer
    from .search import search_documents


# Chroma cosine distances are commonly in [0, 2] for normalized embeddings.
# Keep this configurable because the useful threshold depends on the embedding
# model, corpus, and Chroma distance space.
RELEVANCE_DISTANCE_THRESHOLD = 1.25
MAX_REWRITES = 1


class AgentState(TypedDict, total=False):
    question: str
    search_query: str
    documents: list[dict[str, Any]]
    retry_count: int
    answer: str
    sources: list[dict[str, Any]]
    trace: list[str]
    status: str


def _record(state: AgentState, message: str, **updates: Any) -> dict[str, Any]:
    return {
        **updates,
        "trace": [*state.get("trace", []), message],
    }


def retrieve_node(state: AgentState) -> dict[str, Any]:
    query = state.get("search_query") or state["question"]
    result = search_documents(query, top_k=6)

    documents = result.get("documents", [[]])[0] or []
    metadatas = result.get("metadatas", [[]])[0] or []
    distances = result.get("distances", [[]])[0] or []

    packed = []
    for index, (document, metadata) in enumerate(zip(documents, metadatas)):
        distance = distances[index] if index < len(distances) else None
        packed.append({
            "text": document,
            "metadata": metadata or {},
            "distance": float(distance) if distance is not None else None,
        })

    return _record(
        state,
        f"Retrieved {len(packed)} candidate chunks for: {query}",
        documents=packed,
    )


def grade_documents_node(state: AgentState) -> dict[str, Any]:
    candidates = state.get("documents", [])
    relevant = [
        item for item in candidates
        if item["distance"] is None
        or item["distance"] <= RELEVANCE_DISTANCE_THRESHOLD
    ]

    return _record(
        state,
        f"Relevance filter kept {len(relevant)} of {len(candidates)} chunks "
        f"(distance threshold: {RELEVANCE_DISTANCE_THRESHOLD}).",
        documents=relevant,
    )


def rewrite_query_node(state: AgentState) -> dict[str, Any]:
    # A deterministic rewrite avoids adding another model call to a local,
    # resource-constrained setup. The retry broadens the wording while keeping
    # the original intent intact.
    original = state["question"].strip()
    rewritten = f"{original} key concepts definitions explanation"
    retry_count = state.get("retry_count", 0) + 1

    return _record(
        state,
        f"No sufficiently relevant chunks; retrying with a broader query "
        f"(attempt {retry_count}/{MAX_REWRITES}).",
        search_query=rewritten,
        retry_count=retry_count,
    )


def generate_node(state: AgentState) -> dict[str, Any]:
    items = state.get("documents", [])
    context_parts = []
    sources = []

    for item in items:
        metadata = item.get("metadata", {})
        filename = metadata.get("filename", "Unknown document")
        page = metadata.get("page")
        source_label = f"{filename}, page {page}" if page is not None else filename
        context_parts.append(f"Source: {source_label}\n{item['text']}")
        sources.append({
            "filename": filename,
            "page": page,
            "distance": item.get("distance"),
        })

    context = "\n\n---\n\n".join(context_parts)
    answer = generate_answer(state["question"], context)

    return _record(
        state,
        f"Generated an answer from {len(items)} relevant chunks.",
        answer=answer,
        sources=sources,
        status="answered",
    )


def no_evidence_node(state: AgentState) -> dict[str, Any]:
    message = (
        "I couldn't find sufficiently relevant information in the uploaded "
        "documents to answer this question. Try rephrasing it or upload a "
        "document that covers the topic."
    )
    return _record(
        state,
        "Retry budget exhausted; returned a no-evidence response.",
        answer=message,
        sources=[],
        status="no_evidence",
    )


def route_after_grading(state: AgentState) -> str:
    if state.get("documents"):
        return "generate"
    if state.get("retry_count", 0) < MAX_REWRITES:
        return "rewrite"
    return "no_evidence"


def build_agent():
    graph = StateGraph(AgentState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade_documents", grade_documents_node)
    graph.add_node("rewrite_query", rewrite_query_node)
    graph.add_node("generate", generate_node)
    graph.add_node("no_evidence", no_evidence_node)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "grade_documents")
    graph.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {
            "generate": "generate",
            "rewrite": "rewrite_query",
            "no_evidence": "no_evidence",
        },
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("generate", END)
    graph.add_edge("no_evidence", END)
    return graph.compile()


_AGENT = None


def run_agentic_rag(question: str) -> dict[str, Any]:
    """Run retrieval, relevance grading, one query rewrite, and grounded generation."""
    global _AGENT
    if _AGENT is None:
        _AGENT = build_agent()

    initial_state: AgentState = {
        "question": question.strip(),
        "search_query": question.strip(),
        "documents": [],
        "retry_count": 0,
        "answer": "",
        "sources": [],
        "trace": ["Agent started."],
        "status": "running",
    }
    result = _AGENT.invoke(initial_state)
    return {
        "answer": result.get("answer", ""),
        "sources": result.get("sources", []),
        "trace": result.get("trace", []),
        "status": result.get("status", "unknown"),
    }
