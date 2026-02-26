# RAG Explorer - Advanced RAG Learning Toolkit

RAG Explorer is an interactive learning tool designed to help developers and enthusiasts understand the internal mechanics of Retrieval-Augmented Generation (RAG). 

Unlike simple "chat with PDF" apps, this tool exposes the knobs and levers of a RAG system—allowing you to experiment with chunking strategies, retrieval algorithms, and advanced techniques like HyDE and GraphRAG.

> **Note:** This project allows you to run a full RAG pipeline **100% locally** using Ollama. No API keys or cloud subscriptions are required.

<img width="1897" height="826" alt="image" src="https://github.com/user-attachments/assets/235c704e-606c-4ab5-b358-1389965d3265" />

## 🚀 Key Features

### 🔧 Core Mechanics
- **Transparent Pipeline**: Visualize every step from chunking to retrieval.
- **Custom Chunking**: Compare `Fixed Size`, `Semantic (Sentence-aware)`, and `Paragraph-based` splitting.
- **Adjustable Metrics**: Switch between `Cosine Similarity`, `Euclidean Distance`, and `Inner Product` to see how they affect retrieval.

### 🧠 Advanced RAG Techniques
- **HyDE (Hypothetical Document Embeddings)**: Generates a hallucinated theoretical answer to your question and uses *that* for retrieval, often improving results for complex queries.
- **Hybrid Search**: Combines traditional keyword search (BM25) with vector semantic search using Reciprocal Rank Fusion (RRF).
- **Cross-Encoder Reranking**: Re-scores the top retrieved results using a high-precision `ms-marco-MiniLM` model to filter out false positives.
- **GraphRAG**: Extracts entities and relationships to build a knowledge graph, allowing for multi-hop reasoning (e.g., "How is X related to Y?").

### 📊 Visualization & Analysis
- **Metadata Filtering**: Filter search results by page number or document position.
- **Context Viewer**: See exactly which text chunks were fed to the LLM.
- **Confidence Scores**: Visual indicators (High/Medium/Low) for retrieval relevance.

## 🛠️ Prerequisites

- **OS**: Windows 10/11 (Project includes `start.bat` for Windows)
- **Runtime**: Python 3.8+
- **Container Engine**: Docker Desktop (Required for running Ollama)
- **Disk Space**: ~10GB recommended (for storing local LLMs and embedding models)

## 🔒 Permissions & Security

This application runs locally but requires specific permissions to function:

1.  **File System Access**: 
    - **Read**: To process the PDF files you upload.
    - **Write**: To create a `./pdf_db` directory in the project folder. This is where ChromaDB stores the vector embeddings persistently.
2.  **Network Access (Local)**:
    - **Localhost**: The app needs to communicate with the Ollama API running on `http://localhost:11434`.
    - **Internet**: Required *only* on the first run to download models (llama3.2, nomic-embed-text) and Python packages.

## 🚦 Quick Start

### 1. Installation
Clone the repository and enter the directory:
```bash
git clone https://github.com/jayaditya-ai/ollama-reader.git
cd ollama-reader
```

### 2. Setup Using Script (Windows)
The easiest way to start is using the provided batch script:
1.  Double-click `start.bat`.
2.  The script will:
    - Check if Docker/Ollama is running (and start it if needed).
    - Install necessary Python dependencies.
    - Download required Ollama models (first run only).
    - Launch the Streamlit web interface.

### 3. Manual Setup (Alternative)
If you prefer identifying each step:

**Start Ollama:**
```bash
docker-compose up -d
```

**Install Dependencies:**
```bash
pip install -r requirements.txt
```

**Run the App:**
```bash
streamlit run app.py
```

## 📖 Usage Guide

1.  **Upload**: Use the sidebar to upload a PDF. 
    - *Optional*: Check "Extract Knowledge Graph" if you want to test GraphRAG (Note: This is slower).
2.  **Configure**:
    - **Chunking**: Try "Semantic" for better context preservation.
    - **Search Mode**: Use "Hybrid" for documents with specific technical terms.
3.  **Experiment**:
    - Ask a question.
    - View the **Chunks** tab to see raw retrieval results.
    - Toggle **HyDE** or **Reranking** in the sidebar to see if the answer improves.
4.  **Visualize**: Check the "Knowledge Graph" tab to explore extracted entities.

## 🏗️ Tech Stack

- **UI/Frontend**: Streamlit
- **LLM/Embeddings**: Ollama (Llama 3.2, Nomic-Embed)
- **Vector Store**: ChromaDB
- **Keyword Search**: Rank-BM25
- **Reranking**: Sentence-Transformers (Cross-Encoder)
- **Graph**: NetworkX

## License

MIT License. Built as an educational tool to explore the limits of local RAG.
