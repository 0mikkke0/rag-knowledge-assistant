import streamlit as st
from pathlib import Path
import html

from ingestion import load_pdfs
from chunking import create_chunks
from embeddings import create_vector_database
from search import search_documents
from generator import generate_answer


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="RAG Knowledge Assistant",
    page_icon="📚",
    layout="wide"
)


# =========================================================
# SESSION STATE
# =========================================================

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False

if "answer" not in st.session_state:
    st.session_state.answer = ""

if "sources" not in st.session_state:
    st.session_state.sources = []


# =========================================================
# COLORS
# =========================================================

if st.session_state.dark_mode:
    BG = "#171513"
    CARD = "#211E1A"
    TEXT = "#F5EFE6"
    MUTED = "#B9AEA0"
    BORDER = "#3A342D"
    ACCENT = "#D6B98C"
    INPUT = "#181614"
else:
    BG = "#E8DCC8"
    CARD = "#F8F1E7"
    TEXT = "#302A24"
    MUTED = "#75695D"
    BORDER = "#CDBCA7"
    ACCENT = "#8B6744"
    INPUT = "#FFF9F0"


# =========================================================
# CSS
# =========================================================

st.markdown(
    f"""
    <style>

    .stApp {{
        background-color: {BG};
    }}

    .block-container {{
        max-width: 1050px;
        padding-top: 35px;
        padding-bottom: 60px;
    }}

    /* Hide Streamlit decoration */

    [data-testid="stHeader"] {{
        background: transparent;
    }}

    /* Brand */

    .brand {{
        color: {ACCENT};
        font-size: 13px;
        font-weight: 800;
        letter-spacing: 2px;
        text-align: center;
        margin-bottom: 45px;
    }}

    /* Hero */

    .hero {{
        text-align: center;
        margin-bottom: 45px;
    }}

    .hero-icon {{
        font-size: 48px;
        margin-bottom: 10px;
    }}

    .hero-title {{
        color: {TEXT};
        font-size: 44px;
        font-weight: 800;
        margin-bottom: 15px;
    }}

    .hero-subtitle {{
        color: {MUTED};
        max-width: 700px;
        margin: 0 auto;
        font-size: 16px;
        line-height: 1.7;
    }}

    /* Tags */

    .tags {{
        margin-top: 22px;
        text-align: center;
    }}

    .tag {{
        display: inline-block;
        color: {MUTED};
        background: {CARD};
        border: 1px solid {BORDER};
        border-radius: 20px;
        padding: 6px 12px;
        margin: 4px;
        font-size: 12px;
    }}

    /* Cards */

    .card {{
        background: {CARD};
        border: 1px solid {BORDER};
        border-radius: 18px;
        padding: 25px;
        margin-top: 20px;
        margin-bottom: 10px;
    }}

    .card-title {{
        color: {TEXT};
        font-size: 20px;
        font-weight: 750;
        margin-bottom: 8px;
    }}

    .card-text {{
        color: {MUTED};
        font-size: 14px;
        line-height: 1.6;
    }}

    /* Answer */

    .answer {{
        background: {CARD};
        border: 1px solid {BORDER};
        border-left: 4px solid {ACCENT};
        border-radius: 14px;
        padding: 22px;
        margin-top: 15px;
        color: {TEXT};
        line-height: 1.7;
    }}

    /* Source */

    .source {{
        background: {CARD};
        border: 1px solid {BORDER};
        border-radius: 10px;
        padding: 12px 15px;
        margin-top: 8px;
        color: {MUTED};
    }}

    /* Empty state */

    .empty {{
        background: {CARD};
        border: 1px dashed {BORDER};
        border-radius: 18px;
        text-align: center;
        padding: 55px 20px;
        margin-top: 25px;
    }}

    .empty-icon {{
        font-size: 42px;
    }}

    .empty-title {{
        color: {TEXT};
        font-size: 22px;
        font-weight: 750;
        margin-top: 10px;
    }}

    .empty-text {{
        color: {MUTED};
        max-width: 600px;
        margin: 10px auto 0 auto;
        line-height: 1.7;
    }}

    /* Footer */

    .footer {{
        text-align: center;
        color: {MUTED};
        border-top: 1px solid {BORDER};
        margin-top: 70px;
        padding-top: 25px;
        font-size: 12px;
        line-height: 1.8;
    }}

    .footer-name {{
        color: {ACCENT};
        font-weight: 750;
    }}

    /* Inputs */

    .stTextInput input {{
        background-color: {INPUT} !important;
        color: {TEXT} !important;
        border: 1px solid {BORDER} !important;
        border-radius: 12px !important;
    }}

    .stFileUploader section {{
        background-color: {INPUT} !important;
        border: 1px dashed {BORDER} !important;
        border-radius: 14px !important;
    }}

    .stButton button {{
        border-radius: 12px !important;
        border: 1px solid {BORDER} !important;
    }}

    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# TOP BAR
# =========================================================

left, right = st.columns([6, 1])

with left:
    st.markdown(
        '<div class="brand">ANKITA CHATTERJEE • AI PROJECT</div>',
        unsafe_allow_html=True
    )

with right:

    button_label = (
        "☀️ Light"
        if st.session_state.dark_mode
        else "🌙 Dark"
    )

    if st.button(button_label, use_container_width=True):
        st.session_state.dark_mode = not st.session_state.dark_mode
        st.rerun()


# =========================================================
# HERO
# =========================================================

st.markdown(
    '<div class="hero">'
    '<div class="hero-icon">📚</div>'
    '<div class="hero-title">RAG Knowledge Assistant</div>'
    '<div class="hero-subtitle">'
    'Upload your PDF documents, retrieve relevant information '
    'using semantic search, and generate grounded answers from '
    'your documents.'
    '</div>'
    '<div class="tags">'
    '<span class="tag">RAG</span>'
    '<span class="tag">ChromaDB</span>'
    '<span class="tag">Sentence Transformers</span>'
    '<span class="tag">Ollama</span>'
    '<span class="tag">Streamlit</span>'
    '</div>'
    '</div>',
    unsafe_allow_html=True
)


# =========================================================
# KNOWLEDGE BASE
# =========================================================

st.markdown(
    '<div class="card">'
    '<div class="card-title">📄 Your Knowledge Base</div>'
    '<div class="card-text">'
    'Upload one or more PDF documents to create your searchable '
    'knowledge base.'
    '</div>'
    '</div>',
    unsafe_allow_html=True
)

uploaded_files = st.file_uploader(
    "Choose PDF files",
    type=["pdf"],
    accept_multiple_files=True
)


# =========================================================
# PROCESS DOCUMENTS
# =========================================================

if uploaded_files:

    if st.button(
        "⚡ Process Documents",
        use_container_width=True
    ):

        with st.spinner(
            "Reading PDFs, creating chunks and embeddings..."
        ):

            documents_dir = Path("data/documents")
            documents_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            for uploaded_file in uploaded_files:

                file_path = documents_dir / uploaded_file.name

                with open(file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

            documents = load_pdfs()

            chunks = create_chunks(documents)

            create_vector_database(chunks)

        st.success(
            f"Successfully processed {len(uploaded_files)} PDF(s)."
        )


# =========================================================
# ASK YOUR DOCUMENTS
# =========================================================

st.markdown(
    '<div class="card">'
    '<div class="card-title">💬 Ask Your Documents</div>'
    '<div class="card-text">'
    'Ask a question and the assistant will retrieve the most '
    'relevant information from your documents.'
    '</div>'
    '</div>',
    unsafe_allow_html=True
)

question = st.text_input(
    "Your question",
    placeholder="e.g. What are the two main components of a RAG model?"
)


# =========================================================
# ASK QUESTION
# =========================================================

if st.button(
    "🔎 Ask Question",
    use_container_width=True
):

    if not question.strip():

        st.warning("Please enter a question.")

    else:

        with st.spinner("Searching your documents..."):

            results = search_documents(
                question,
                top_k=5
            )

            documents = results["documents"][0]
            metadatas = results["metadatas"][0]

            context_parts = []

            for document, metadata in zip(
                documents,
                metadatas
            ):

                context_parts.append(
                    f"Source: {metadata['filename']}\n"
                    f"{document}"
                )

            context = "\n\n---\n\n".join(
                context_parts
            )

            answer = generate_answer(
                question,
                context
            )

            st.session_state.answer = answer
            st.session_state.sources = metadatas


# =========================================================
# ANSWER
# =========================================================

if st.session_state.answer:

    st.markdown(
        '<div class="card-title" style="margin-top:30px;">'
        '💡 Answer'
        '</div>',
        unsafe_allow_html=True
    )

    safe_answer = html.escape(
        st.session_state.answer
    )

    st.markdown(
        f'<div class="answer">{safe_answer}</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="card-title" style="margin-top:30px;">'
        '📚 Sources'
        '</div>',
        unsafe_allow_html=True
    )

    shown = set()

    for source in st.session_state.sources:

        filename = source["filename"]

        if filename not in shown:

            safe_filename = html.escape(filename)

            st.markdown(
                f'<div class="source">📄 {safe_filename}</div>',
                unsafe_allow_html=True
            )

            shown.add(filename)


# =========================================================
# EMPTY STATE
# =========================================================

else:

    st.markdown(
        '<div class="empty">'
        '<div class="empty-icon">✦</div>'
        '<div class="empty-title">'
        'Your documents. Your knowledge.'
        '</div>'
        '<div class="empty-text">'
        'Upload your PDFs above and ask questions. '
        'The assistant retrieves relevant passages and '
        'generates answers grounded in your documents.'
        '</div>'
        '</div>',
        unsafe_allow_html=True
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown(
    '<div class="footer">'
    '<div>Built & designed by '
    '<span class="footer-name">Ankita Chatterjee</span>'
    '</div>'
    '<div>© 2026 Ankita Chatterjee. All rights reserved.</div>'
    '<div>'
    'This project contains original implementation and design '
    'by Ankita Chatterjee. Reproduction, redistribution, or '
    'commercial use requires permission from the author.'
    '</div>'
    '</div>',
    unsafe_allow_html=True
)