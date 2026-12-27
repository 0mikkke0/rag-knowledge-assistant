from app.agentic_rag import (
    grade_documents_node,
    route_after_grading,
)


def test_grader_keeps_relevant_chunks():
    state = {
        "documents": [
            {"text": "relevant", "metadata": {}, "distance": 0.4},
            {"text": "irrelevant", "metadata": {}, "distance": 1.8},
        ],
        "trace": [],
    }
    result = grade_documents_node(state)
    assert [item["text"] for item in result["documents"]] == ["relevant"]


def test_router_retries_when_no_documents_and_budget_remains():
    assert route_after_grading({"documents": [], "retry_count": 0}) == "rewrite"


def test_router_stops_when_retry_budget_is_exhausted():
    assert route_after_grading({"documents": [], "retry_count": 1}) == "no_evidence"
