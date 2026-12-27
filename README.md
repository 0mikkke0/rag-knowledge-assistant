# RAG Knowledge Assistant — Agentic RAG

A local-first PDF question-answering application that uses a LangGraph workflow to retrieve, grade, retry, and generate answers grounded in uploaded documents.

## Agent workflow

1. **Retrieve** — search ChromaDB for candidate chunks.
2. **Grade** — filter weak matches using Chroma distance scores.
3. **Rewrite** — if no chunks pass the relevance threshold, broaden the query once and retrieve again.
4. **Generate** — ask the local Ollama model to answer from accepted context.
5. **No-evidence response** — if retrieval still finds no acceptable context, return an explicit no-evidence response.

The Streamlit interface displays source information and the agent execution trace.

## Architecture

```text
Question -> Retrieve -> Grade -> Generate -> Answer + sources
                         |
                         +-> Rewrite (one retry) -> Retrieve
                         |
                         +-> No-evidence response
```

## Stack

- Streamlit — UI
- LangGraph — stateful agent workflow
- ChromaDB — vector store
- Sentence Transformers — local embeddings
- Ollama — local answer generation (Gemma 3:1B by default)
- PyPDF — PDF text extraction

## Setup

1. Use Python 3.10+ and create a virtual environment.
2. Install dependencies: `pip install -r requirements.txt`
3. Install/start Ollama and pull the model:

   ```bash
   ollama pull gemma3:1b
   ollama serve
   ```

4. Start the app from the repository root:

   ```bash
   streamlit run app/app.py
   ```

## Configuration and limitations

- `RELEVANCE_DISTANCE_THRESHOLD = 1.25` and `MAX_REWRITES = 1` are starting values in `app/agentic_rag.py`; calibrate the distance threshold against representative queries for your collection.
- Query rewriting is deterministic in this first version to avoid extra local model calls.
- Distance-based grading is a lightweight retrieval heuristic, not a semantic LLM judge.
- Page numbers are shown only when ingestion metadata contains them; the existing ingestion pipeline may currently store filenames only.
- The workflow improves retrieval control and observability; it does not make the local language model intrinsically more capable.

## Tests

Run from the repository root with `pytest -q`.
