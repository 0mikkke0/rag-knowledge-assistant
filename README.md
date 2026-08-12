# 📚 RAG Knowledge Assistant

An end-to-end **Retrieval-Augmented Generation (RAG)** application that allows users to upload PDF documents and ask questions about their contents.

The system retrieves relevant information from the uploaded documents using semantic search and generates grounded answers using a local Large Language Model.

## ✨ Features

* 📄 Upload multiple PDF documents
* ✂️ Split documents into manageable text chunks
* 🧠 Generate semantic embeddings using Sentence Transformers
* 🔎 Perform similarity-based document retrieval
* 🗄️ Store and search embeddings using ChromaDB
* 🤖 Generate answers using a local LLM through Ollama
* 💬 Interactive Streamlit web interface
* 🌙 Light and dark UI modes
* 📚 Display sources used to generate answers

## 🏗️ Architecture

```text
PDF Documents
      │
      ▼
 PDF Ingestion
      │
      ▼
 Text Chunking
      │
      ▼
 Sentence Transformers
      │
      ▼
   Embeddings
      │
      ▼
   ChromaDB
      │
      │
      │  User Question
      │       │
      │       ▼
      │   Query Embedding
      │       │
      └───────┤
              ▼
       Similarity Search
              │
              ▼
       Relevant Chunks
              │
              ▼
        Ollama / LLM
              │
              ▼
        Grounded Answer
              │
              ▼
        Streamlit UI
```

## 🛠️ Tech Stack

| Technology            | Purpose                |
| --------------------- | ---------------------- |
| Python                | Core application logic |
| Streamlit             | Web interface          |
| Sentence Transformers | Text embeddings        |
| ChromaDB              | Vector database        |
| Ollama                | Local LLM inference    |
| PyPDF                 | PDF text extraction    |

## 📁 Project Structure

```text
rag-knowledge-assistant/
│
├── app/
│   ├── app.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── generator.py
│   ├── ingestion.py
│   ├── rag.py
│   └── search.py
│
├── data/
│   └── documents/
│
├── vectorstore/
│
├── .gitignore
└── README.md
```

> The `.env`, uploaded documents, vector database files, and virtual environment are excluded from version control.

## 🚀 How It Works

### 1. Document ingestion

The user uploads PDF documents through the Streamlit interface.

The application extracts the text from the PDFs.

### 2. Chunking

Large documents are divided into smaller text chunks.

This makes it possible to retrieve only the relevant portions of a document instead of passing the entire document to the language model.

### 3. Embedding generation

Each chunk is converted into a numerical vector using a Sentence Transformer embedding model.

These vectors represent the semantic meaning of the text.

### 4. Vector storage

The embeddings and their corresponding text are stored in ChromaDB.

ChromaDB allows the application to efficiently search for semantically similar content.

### 5. Retrieval

When the user asks a question, the question is converted into an embedding.

The system searches ChromaDB and retrieves the most relevant document chunks.

### 6. Generation

The retrieved chunks are provided as context to the language model running through Ollama.

The model generates an answer grounded in the retrieved information.

### 7. Response

The generated answer and the source documents are displayed through the Streamlit interface.

## 💻 Installation

Clone the repository:

```bash
git clone https://github.com/0mikkke0/rag-knowledge-assistant.git
cd rag-knowledge-assistant
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Make sure Ollama is installed and the required local model is available.

## ▶️ Running the Application

From the project root:

```bash
python -m streamlit run app/app.py
```

The Streamlit application will open in your browser.

## 🔐 Environment Variables

Any API keys or secrets should be stored in a `.env` file and **must not be committed to GitHub**.

Example:

```text
OPENAI_API_KEY=your_key_here
```

Do not upload real API keys, passwords, or other credentials to the repository.

## 🎯 Project Purpose

This project was built to demonstrate the core concepts behind Retrieval-Augmented Generation systems, including:

* document processing
* text chunking
* semantic embeddings
* vector databases
* similarity search
* context retrieval
* local LLM generation
* AI application development

## 🔮 Future Improvements

Potential improvements include:

* Support for additional document formats
* Better chunking strategies
* Hybrid keyword + semantic retrieval
* Reranking retrieved documents
* Conversation memory
* Multiple embedding models
* Retrieval evaluation metrics
* Improved citation and source highlighting
* FastAPI backend with a separate React frontend
* Authentication and multi-user support

## 👩‍💻 Author

**Ankita Chatterjee**

Built and designed as an AI/ML portfolio project.

© 2026 Ankita Chatterjee. All rights reserved.

This project contains original implementation and design by Ankita Chatterjee. Reproduction, redistribution, or commercial use of the original work requires permission from the author.
