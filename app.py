"""
RAG Explorer - Advanced RAG Learning Toolkit
Explore Metadata, HyDE, Hybrid Search, Reranking, and GraphRAG with Ollama
"""

import os
import sys
import re
import requests
import json
from pathlib import Path
from typing import List, Tuple, Dict, Optional, Any
import streamlit as st
import streamlit.components.v1 as components
import time

# Core dependencies
try:
    from PyPDF2 import PdfReader
    import chromadb
    from chromadb.config import Settings
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from rank_bm25 import BM25Okapi
    import networkx as nx
except ImportError:
    st.error("Installing required packages... Please refresh the page after installation completes.")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
        "PyPDF2", "chromadb", "langchain-text-splitters", "requests", "streamlit",
        "rank-bm25", "networkx"])
    st.rerun()

# Optional: Cross-encoder (lazy load to avoid slow startup)
RERANKER_AVAILABLE = False
try:
    from sentence_transformers import CrossEncoder
    RERANKER_AVAILABLE = True
except ImportError:
    pass


def load_custom_css():
    css_path = Path(__file__).parent / "style.css"
    with open(css_path, "r") as f:
        css_content = f.read()

    st.markdown(f"""
    <style>
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    [data-testid="stHeader"] {{background: transparent;}}

    .main-header {{
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
        padding: 1.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(99, 102, 241, 0.3);
    }}
    .main-header h1 {{ color: white; font-size: 2rem; font-weight: 700; margin: 0; }}
    .main-header p {{ color: rgba(255, 255, 255, 0.9); margin: 0.5rem 0 0 0; font-size: 0.95rem; }}

    .chunk-card {{
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
    }}
    .score-high {{ color: #10b981; font-weight: bold; }}
    .score-medium {{ color: #f59e0b; font-weight: bold; }}
    .score-low {{ color: #ef4444; font-weight: bold; }}
    .step-box {{
        background: rgba(99, 102, 241, 0.1);
        border-left: 4px solid #6366f1;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 0 8px 8px 0;
    }}
    .entity-card {{
        background: rgba(139, 92, 246, 0.1);
        border: 1px solid rgba(139, 92, 246, 0.3);
        border-radius: 8px;
        padding: 0.75rem;
        margin: 0.25rem;
        display: inline-block;
    }}
    .hyde-box {{
        background: rgba(16, 185, 129, 0.1);
        border: 1px solid rgba(16, 185, 129, 0.3);
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
    }}

    {css_content}
    </style>
    """, unsafe_allow_html=True)


class KnowledgeGraph:
    """Simple knowledge graph using NetworkX."""

    def __init__(self):
        self.graph = nx.DiGraph()
        self.entity_to_chunks: Dict[str, List[str]] = {}

    def add_entity(self, entity: str, entity_type: str, description: str, chunk_id: str):
        self.graph.add_node(entity, type=entity_type, description=description)
        if entity not in self.entity_to_chunks:
            self.entity_to_chunks[entity] = []
        if chunk_id not in self.entity_to_chunks[entity]:
            self.entity_to_chunks[entity].append(chunk_id)

    def add_relationship(self, source: str, relation: str, target: str):
        if source in self.graph and target in self.graph:
            self.graph.add_edge(source, target, relation=relation)

    def get_related_entities(self, entity: str, hops: int = 2) -> Dict[str, int]:
        if entity not in self.graph:
            return {}
        try:
            return dict(nx.single_source_shortest_path_length(self.graph, entity, cutoff=hops))
        except:
            return {}

    def get_entity_chunks(self, entity: str) -> List[str]:
        return self.entity_to_chunks.get(entity, [])

    def get_all_entities(self) -> List[Dict]:
        return [
            {"entity": n, "type": self.graph.nodes[n].get("type", "UNKNOWN"),
             "description": self.graph.nodes[n].get("description", "")}
            for n in self.graph.nodes()
        ]

    def get_all_relationships(self) -> List[Dict]:
        return [
            {"source": u, "relation": d.get("relation", "related"), "target": v}
            for u, v, d in self.graph.edges(data=True)
        ]

    def to_vis_js(self) -> Tuple[List[Dict], List[Dict]]:
        """Convert to vis.js format for visualization."""
        type_colors = {
            "PERSON": "#ef4444", "ORG": "#3b82f6", "LOCATION": "#10b981",
            "CONCEPT": "#8b5cf6", "DATE": "#f59e0b", "UNKNOWN": "#6b7280"
        }
        nodes = [
            {"id": n, "label": n[:20], "title": self.graph.nodes[n].get("description", n),
             "color": type_colors.get(self.graph.nodes[n].get("type", "UNKNOWN"), "#6b7280")}
            for n in self.graph.nodes()
        ]
        edges = [
            {"from": u, "to": v, "label": d.get("relation", ""), "arrows": "to"}
            for u, v, d in self.graph.edges(data=True)
        ]
        return nodes, edges


class RAGExplorer:
    """Advanced RAG system with multiple retrieval strategies."""

    # Chunking strategies
    CHUNKING_STRATEGIES = {
        "fixed": {"name": "Fixed Size", "simple": "Cuts text at exact character counts. Predictable but may split sentences."},
        "semantic": {"name": "Semantic (Sentence-aware)", "simple": "Groups complete sentences together. Smarter but sizes vary."},
        "paragraph": {"name": "Paragraph-based", "simple": "Uses natural paragraph breaks. Best when paragraphs = distinct ideas."}
    }

    # Distance metrics
    DISTANCE_METRICS = {
        "cosine": {"name": "Cosine Similarity", "simple": "Compares direction of meaning, ignoring length. Best default choice."},
        "l2": {"name": "Euclidean (L2)", "simple": "Straight-line distance in meaning space. Good for exact matches."},
        "ip": {"name": "Inner Product", "simple": "Dot product of vectors. Works with normalized embeddings."}
    }

    # Embedding models available in Ollama
    EMBEDDING_MODELS = {
        "nomic-embed-text": {"name": "Nomic Embed", "dims": 768, "desc": "Good all-rounder, long context"},
        "mxbai-embed-large": {"name": "MixedBread Large", "dims": 1024, "desc": "High accuracy"},
        "all-minilm": {"name": "All-MiniLM", "dims": 384, "desc": "Fast and lightweight"},
    }

    # Search modes
    SEARCH_MODES = {
        "semantic": {"name": "Semantic Only", "simple": "Vector similarity search based on meaning"},
        "keyword": {"name": "Keyword Only (BM25)", "simple": "Traditional keyword matching"},
        "hybrid": {"name": "Hybrid (Semantic + BM25)", "simple": "Combines both with rank fusion"}
    }

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200,
                 distance_metric: str = "cosine", chunking_strategy: str = "fixed",
                 embed_model: str = "nomic-embed-text"):
        self.ollama_url = "http://localhost:11434"
        self.model = "llama3.2"
        self.embed_model = embed_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.distance_metric = distance_metric
        self.chunking_strategy = chunking_strategy

        # BM25 index (built after processing)
        self.bm25_index = None
        self.bm25_chunks = []

        # Knowledge graph
        self.knowledge_graph = KnowledgeGraph()

        # Cross-encoder reranker (lazy loaded)
        self.reranker = None

        # ChromaDB
        self.client = chromadb.Client(Settings(
            anonymized_telemetry=False,
            is_persistent=True,
            persist_directory="./pdf_db"
        ))

        self.collection_name = f"pdfs_{chunk_size}_{chunk_overlap}_{distance_metric}_{chunking_strategy}_{embed_model}"
        try:
            self.collection = self.client.get_collection(self.collection_name)
        except:
            self.collection = self.client.create_collection(
                self.collection_name,
                metadata={"hnsw:space": distance_metric}
            )

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    def load_reranker(self):
        """Lazy load the cross-encoder reranker."""
        if self.reranker is None and RERANKER_AVAILABLE:
            self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        return self.reranker is not None

    # === Chunking Methods ===
    def _split_into_sentences(self, text: str) -> List[str]:
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]

    def _chunk_by_sentences(self, text: str) -> List[str]:
        sentences = self._split_into_sentences(text)
        chunks, current_chunk, current_length = [], [], 0
        for sentence in sentences:
            if len(sentence) > self.chunk_size:
                if current_chunk:
                    chunks.append(" ".join(current_chunk))
                    current_chunk, current_length = [], 0
                chunks.append(sentence)
                continue
            if current_length + len(sentence) + 1 > self.chunk_size and current_chunk:
                chunks.append(" ".join(current_chunk))
                overlap_sentences = []
                overlap_len = 0
                for s in reversed(current_chunk):
                    if overlap_len + len(s) < self.chunk_overlap:
                        overlap_sentences.insert(0, s)
                        overlap_len += len(s) + 1
                    else:
                        break
                current_chunk = overlap_sentences
                current_length = overlap_len
            current_chunk.append(sentence)
            current_length += len(sentence) + 1
        if current_chunk:
            chunks.append(" ".join(current_chunk))
        return chunks

    def _chunk_by_paragraphs(self, text: str) -> List[str]:
        paragraphs = [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]
        chunks, current_chunk, current_length = [], [], 0
        for para in paragraphs:
            if len(para) > self.chunk_size:
                if current_chunk:
                    chunks.append("\n\n".join(current_chunk))
                    current_chunk, current_length = [], 0
                chunks.extend(self._chunk_by_sentences(para))
                continue
            if current_length + len(para) + 2 > self.chunk_size and current_chunk:
                chunks.append("\n\n".join(current_chunk))
                current_chunk, current_length = [], 0
            current_chunk.append(para)
            current_length += len(para) + 2
        if current_chunk:
            chunks.append("\n\n".join(current_chunk))
        return chunks

    def split_text(self, text: str) -> List[str]:
        if self.chunking_strategy == "semantic":
            return self._chunk_by_sentences(text)
        elif self.chunking_strategy == "paragraph":
            return self._chunk_by_paragraphs(text)
        return self.splitter.split_text(text)

    # === Ollama Methods ===
    def check_ollama(self) -> Tuple[bool, str]:
        try:
            response = requests.get(f"{self.ollama_url}/api/tags", timeout=5)
            response.raise_for_status()
            return True, "Ollama is running"
        except:
            return False, "Ollama is not running"

    def check_model(self, model_name: str) -> bool:
        try:
            response = requests.get(f"{self.ollama_url}/api/tags", timeout=5)
            models = response.json().get("models", [])
            return any(model_name in m["name"] for m in models)
        except:
            return False

    def pull_model(self, model_name: str) -> bool:
        try:
            response = requests.post(f"{self.ollama_url}/api/pull",
                json={"name": model_name}, stream=True, timeout=1800)
            for line in response.iter_lines():
                if line and json.loads(line).get("status") == "success":
                    return True
            return True
        except:
            return False

    def get_embedding(self, text: str) -> List[float]:
        response = requests.post(f"{self.ollama_url}/api/embeddings",
            json={"model": self.embed_model, "prompt": text})
        return response.json()["embedding"]

    def generate(self, prompt: str) -> str:
        response = requests.post(f"{self.ollama_url}/api/generate",
            json={"model": self.model, "prompt": prompt, "stream": False})
        return response.json()["response"]

    # === HyDE (Hypothetical Document Embeddings) ===
    def generate_hypothetical_document(self, query: str) -> str:
        prompt = f"""Write a detailed paragraph that would answer this question, as if it came from a document:

Question: {query}

Write a factual, informative paragraph (about 100-150 words) that directly answers this question:"""
        return self.generate(prompt)

    # === Entity Extraction for GraphRAG ===
    def extract_entities(self, text: str) -> List[Dict]:
        prompt = f"""Extract named entities from this text. Return ONLY a JSON array.
Each entity should have: "entity" (name), "type" (PERSON, ORG, LOCATION, CONCEPT, DATE), "description" (brief).

Text: {text[:1500]}

Return JSON array only, no other text:"""
        try:
            response = self.generate(prompt)
            # Try to extract JSON from response
            match = re.search(r'\[.*\]', response, re.DOTALL)
            if match:
                return json.loads(match.group())
        except:
            pass
        return []

    def extract_relationships(self, text: str, entities: List[str]) -> List[Dict]:
        if len(entities) < 2:
            return []
        prompt = f"""Given these entities: {entities[:10]}
Extract relationships from this text. Return ONLY a JSON array.
Each relationship: "source", "relation" (verb/relationship type), "target"

Text: {text[:1000]}

Return JSON array only:"""
        try:
            response = self.generate(prompt)
            match = re.search(r'\[.*\]', response, re.DOTALL)
            if match:
                return json.loads(match.group())
        except:
            pass
        return []

    # === PDF Processing ===
    def process_pdf(self, pdf_file, progress_callback=None, extract_entities: bool = False) -> Tuple[List[Dict], str]:
        """Process PDF with page-level metadata tracking."""
        if progress_callback:
            progress_callback(0, "Reading PDF...")

        reader = PdfReader(pdf_file)
        pages_text = []
        full_text = ""

        for page_num, page in enumerate(reader.pages):
            page_text = page.extract_text() or ""
            pages_text.append({"page": page_num + 1, "text": page_text})
            full_text += page_text + "\n"
            if progress_callback:
                progress_callback(0.1 * (page_num + 1) / len(reader.pages), f"Reading page {page_num + 1}...")

        # Chunk with page tracking
        if progress_callback:
            progress_callback(0.15, "Creating chunks with metadata...")

        chunks_with_meta = []
        current_page = 1
        char_count = 0

        raw_chunks = self.split_text(full_text)

        # Map chunks to pages
        for i, chunk in enumerate(raw_chunks):
            # Find which page this chunk starts on
            chunk_start = full_text.find(chunk[:100]) if len(chunk) > 100 else full_text.find(chunk)
            page_for_chunk = 1
            running_chars = 0
            for p in pages_text:
                running_chars += len(p["text"]) + 1
                if chunk_start < running_chars:
                    page_for_chunk = p["page"]
                    break

            # Detect if chunk has numbers/code
            has_numbers = bool(re.search(r'\d+\.?\d*', chunk))
            has_code = bool(re.search(r'[{}()\[\];=<>]|def |class |import |function', chunk))

            chunks_with_meta.append({
                "text": chunk,
                "page": page_for_chunk,
                "chunk_index": i,
                "word_count": len(chunk.split()),
                "char_count": len(chunk),
                "has_numbers": has_numbers,
                "has_code": has_code,
                "position": "start" if i < len(raw_chunks) * 0.2 else "end" if i > len(raw_chunks) * 0.8 else "middle"
            })

        # Clear existing data
        pdf_name = pdf_file.name.replace(".pdf", "")
        try:
            existing = self.collection.get(where={"source": pdf_name})
            if existing["ids"]:
                self.collection.delete(ids=existing["ids"])
        except:
            pass

        # Reset knowledge graph
        self.knowledge_graph = KnowledgeGraph()

        # Store chunks with embeddings
        total = len(chunks_with_meta)
        for i, chunk_data in enumerate(chunks_with_meta):
            progress_pct = 0.2 + (0.6 * i / total) if not extract_entities else 0.2 + (0.4 * i / total)
            if progress_callback:
                progress_callback(progress_pct, f"Embedding chunk {i + 1}/{total}...")

            embedding = self.get_embedding(chunk_data["text"])
            chunk_id = f"{pdf_name}_{i}"

            self.collection.add(
                embeddings=[embedding],
                documents=[chunk_data["text"]],
                ids=[chunk_id],
                metadatas=[{
                    "source": pdf_name,
                    "page": chunk_data["page"],
                    "chunk_index": chunk_data["chunk_index"],
                    "word_count": chunk_data["word_count"],
                    "char_count": chunk_data["char_count"],
                    "has_numbers": chunk_data["has_numbers"],
                    "has_code": chunk_data["has_code"],
                    "position": chunk_data["position"]
                }]
            )

            # Entity extraction for GraphRAG
            if extract_entities and i < 30:  # Limit to first 30 chunks for speed
                if progress_callback:
                    progress_callback(0.6 + (0.35 * i / min(total, 30)), f"Extracting entities from chunk {i + 1}...")
                entities = self.extract_entities(chunk_data["text"])
                entity_names = []
                for ent in entities:
                    if isinstance(ent, dict) and "entity" in ent:
                        self.knowledge_graph.add_entity(
                            ent["entity"], ent.get("type", "CONCEPT"),
                            ent.get("description", ""), chunk_id
                        )
                        entity_names.append(ent["entity"])

                # Extract relationships
                if len(entity_names) >= 2:
                    rels = self.extract_relationships(chunk_data["text"], entity_names)
                    for rel in rels:
                        if isinstance(rel, dict) and all(k in rel for k in ["source", "relation", "target"]):
                            self.knowledge_graph.add_relationship(rel["source"], rel["relation"], rel["target"])

        # Build BM25 index
        self.bm25_chunks = [c["text"] for c in chunks_with_meta]
        tokenized = [chunk.lower().split() for chunk in self.bm25_chunks]
        self.bm25_index = BM25Okapi(tokenized)

        if progress_callback:
            progress_callback(1.0, "Complete!")

        return chunks_with_meta, full_text

    # === Search Methods ===
    def search_semantic(self, query: str, n_results: int = 5, page_filter: Optional[Tuple[int, int]] = None,
                       use_hyde: bool = False) -> Dict:
        """Semantic search with optional HyDE and page filtering."""
        hyde_doc = None
        if use_hyde:
            hyde_doc = self.generate_hypothetical_document(query)
            query_embedding = self.get_embedding(hyde_doc)
        else:
            query_embedding = self.get_embedding(query)

        # Build where clause for filtering
        where_clause = None
        if page_filter:
            where_clause = {"$and": [
                {"page": {"$gte": page_filter[0]}},
                {"page": {"$lte": page_filter[1]}}
            ]}

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_clause,
            include=["documents", "distances", "metadatas"]
        )

        similarities = []
        for dist in (results["distances"][0] if results["distances"] else []):
            if self.distance_metric == "cosine":
                similarities.append(1 - dist)
            elif self.distance_metric == "l2":
                similarities.append(1 / (1 + dist))
            else:
                similarities.append(dist)

        return {
            "documents": results["documents"][0] if results["documents"] else [],
            "similarities": similarities,
            "metadatas": results["metadatas"][0] if results["metadatas"] else [],
            "hyde_document": hyde_doc,
            "query_embedding_preview": query_embedding[:10]
        }

    def search_bm25(self, query: str, n_results: int = 5) -> Dict:
        """BM25 keyword search."""
        if not self.bm25_index:
            return {"documents": [], "scores": []}

        tokenized_query = query.lower().split()
        scores = self.bm25_index.get_scores(tokenized_query)

        # Get top results
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:n_results]

        return {
            "documents": [self.bm25_chunks[i] for i, _ in ranked],
            "scores": [s for _, s in ranked],
            "indices": [i for i, _ in ranked]
        }

    def search_hybrid(self, query: str, n_results: int = 5, alpha: float = 0.5,
                     page_filter: Optional[Tuple[int, int]] = None, use_hyde: bool = False) -> Dict:
        """Hybrid search using Reciprocal Rank Fusion."""
        semantic = self.search_semantic(query, n_results * 2, page_filter, use_hyde)
        bm25 = self.search_bm25(query, n_results * 2)

        # RRF fusion
        k = 60
        doc_scores = {}

        # Semantic scores
        for rank, (doc, sim) in enumerate(zip(semantic["documents"], semantic["similarities"])):
            doc_scores[doc] = doc_scores.get(doc, 0) + alpha * (1 / (k + rank + 1))

        # BM25 scores
        for rank, doc in enumerate(bm25["documents"]):
            doc_scores[doc] = doc_scores.get(doc, 0) + (1 - alpha) * (1 / (k + rank + 1))

        # Sort and return top results
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)[:n_results]

        return {
            "documents": [d for d, _ in sorted_docs],
            "fusion_scores": [s for _, s in sorted_docs],
            "semantic_results": semantic,
            "bm25_results": bm25,
            "hyde_document": semantic.get("hyde_document")
        }

    def rerank(self, query: str, documents: List[str], top_k: int = 5) -> List[Tuple[str, float, int]]:
        """Rerank documents using cross-encoder."""
        if not self.load_reranker():
            return [(doc, 0.0, i) for i, doc in enumerate(documents[:top_k])]

        pairs = [(query, doc) for doc in documents]
        scores = self.reranker.predict(pairs)

        ranked = sorted(enumerate(zip(documents, scores)), key=lambda x: x[1][1], reverse=True)
        return [(doc, score, orig_idx) for orig_idx, (doc, score) in ranked[:top_k]]

    def search_graph(self, query: str, n_results: int = 5) -> Dict:
        """Graph-enhanced search using entity expansion."""
        # Extract entities from query
        query_entities = self.extract_entities(query)
        entity_names = [e["entity"] for e in query_entities if isinstance(e, dict)]

        # Expand via graph
        expanded_chunks = set()
        for entity in entity_names:
            # Direct chunks
            expanded_chunks.update(self.knowledge_graph.get_entity_chunks(entity))
            # Related entities' chunks
            related = self.knowledge_graph.get_related_entities(entity, hops=2)
            for rel_entity in related:
                expanded_chunks.update(self.knowledge_graph.get_entity_chunks(rel_entity))

        # Also do semantic search
        semantic = self.search_semantic(query, n_results)

        # Combine: boost chunks that appear in both
        all_docs = {}
        for doc in semantic["documents"]:
            all_docs[doc] = {"semantic": True, "graph": False, "score": 1.0}

        # Boost graph-matched chunks
        try:
            for chunk_id in list(expanded_chunks)[:20]:
                result = self.collection.get(ids=[chunk_id], include=["documents"])
                if result["documents"]:
                    doc = result["documents"][0]
                    if doc in all_docs:
                        all_docs[doc]["graph"] = True
                        all_docs[doc]["score"] += 0.5  # Boost
                    else:
                        all_docs[doc] = {"semantic": False, "graph": True, "score": 0.5}
        except:
            pass

        sorted_docs = sorted(all_docs.items(), key=lambda x: x[1]["score"], reverse=True)[:n_results]

        return {
            "documents": [d for d, _ in sorted_docs],
            "doc_info": [info for _, info in sorted_docs],
            "query_entities": query_entities,
            "expanded_entities": list(expanded_chunks)[:10]
        }

    def generate_answer(self, question: str, context_docs: List[str], prompt_template: str = None) -> Tuple[str, str]:
        context = "\n\n---\n\n".join(context_docs)
        if prompt_template is None:
            prompt_template = """Answer based ONLY on the context below. If not found, say so.

Context:
{context}

Question: {question}

Answer:"""
        full_prompt = prompt_template.format(context=context, question=question)
        return self.generate(full_prompt), full_prompt


# === Streamlit UI ===
def main():
    st.set_page_config(page_title="RAG Explorer", page_icon="🔬", layout="wide", initial_sidebar_state="expanded")
    load_custom_css()

    # Session state initialization
    defaults = {
        'chunks_meta': [], 'raw_text': '', 'pdf_loaded': False, 'pdf_name': None,
        'last_results': None, 'last_answer': None, 'last_prompt': None
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🔬 RAG Explorer - Advanced</h1>
        <p>Metadata Filtering • HyDE • Hybrid Search • Reranking • GraphRAG</p>
    </div>
    """, unsafe_allow_html=True)

    # === SIDEBAR ===
    with st.sidebar:
        st.markdown("### ⚙️ RAG Configuration")

        # Chunking
        st.markdown("#### 📄 Chunking")
        chunking_strategy = st.selectbox("Strategy", list(RAGExplorer.CHUNKING_STRATEGIES.keys()),
            format_func=lambda x: RAGExplorer.CHUNKING_STRATEGIES[x]["name"])
        chunk_size = st.slider("Chunk Size", 200, 2000, 1000, 100)
        chunk_overlap = st.slider("Overlap", 0, 500, 200, 50)

        # Embedding model
        st.markdown("#### 🧠 Embedding Model")
        embed_model = st.selectbox("Model", list(RAGExplorer.EMBEDDING_MODELS.keys()),
            format_func=lambda x: RAGExplorer.EMBEDDING_MODELS[x]["name"])

        # Retrieval
        st.markdown("#### 🔍 Retrieval")
        search_mode = st.selectbox("Search Mode", list(RAGExplorer.SEARCH_MODES.keys()),
            format_func=lambda x: RAGExplorer.SEARCH_MODES[x]["name"])
        top_k = st.slider("Top-K", 1, 10, 3)

        # Advanced options
        st.markdown("#### 🚀 Enhancements")
        use_hyde = st.checkbox("Enable HyDE", help="Generate hypothetical answer for better retrieval")
        use_reranking = st.checkbox("Enable Reranking", help="Cross-encoder reranking (slower but better)")
        if use_reranking and not RERANKER_AVAILABLE:
            st.warning("Install sentence-transformers: pip install sentence-transformers")

        distance_metric = st.selectbox("Distance Metric", list(RAGExplorer.DISTANCE_METRICS.keys()),
            format_func=lambda x: RAGExplorer.DISTANCE_METRICS[x]["name"])

        st.markdown("---")

        # Initialize RAG
        settings_key = f"{chunk_size}_{chunk_overlap}_{distance_metric}_{chunking_strategy}_{embed_model}"
        if 'rag' not in st.session_state or st.session_state.get('settings_key') != settings_key:
            try:
                st.session_state.rag = RAGExplorer(chunk_size, chunk_overlap, distance_metric, chunking_strategy, embed_model)
                st.session_state.settings_key = settings_key
            except Exception as e:
                st.error(f"Init failed: {e}")
                st.stop()

        # Check Ollama
        is_running, _ = st.session_state.rag.check_ollama()
        if not is_running:
            st.error("Ollama offline. Run: ollama serve")
            st.stop()
        st.success("✓ Ollama Connected")

        # Check models
        if not st.session_state.rag.check_model("llama3.2"):
            if st.button("📥 Download llama3.2"):
                st.session_state.rag.pull_model("llama3.2")
                st.rerun()
            st.stop()
        if not st.session_state.rag.check_model(embed_model):
            if st.button(f"📥 Download {embed_model}"):
                st.session_state.rag.pull_model(embed_model)
                st.rerun()
            st.stop()

        st.markdown("---")

        # PDF Upload
        st.markdown("### 📄 Document")
        uploaded_file = st.file_uploader("Upload PDF", type="pdf")
        extract_graph = st.checkbox("Extract Knowledge Graph", help="Extract entities and relationships (slower)")

        if uploaded_file and st.button("🚀 Process PDF", type="primary", use_container_width=True):
            progress = st.progress(0)
            status = st.empty()

            def update(p, m):
                progress.progress(p)
                status.caption(m)

            chunks_meta, raw_text = st.session_state.rag.process_pdf(uploaded_file, update, extract_graph)
            st.session_state.chunks_meta = chunks_meta
            st.session_state.raw_text = raw_text
            st.session_state.pdf_loaded = True
            st.session_state.pdf_name = uploaded_file.name
            st.session_state.last_results = None
            status.caption(f"✓ {len(chunks_meta)} chunks created")
            time.sleep(0.5)
            st.rerun()

        if st.session_state.pdf_loaded:
            st.success(f"✓ {st.session_state.pdf_name}")
            st.caption(f"{len(st.session_state.chunks_meta)} chunks")

    # === MAIN CONTENT ===
    if not st.session_state.pdf_loaded:
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.markdown("### 👋 Welcome to Advanced RAG Explorer!")
            st.markdown("""
            **New Features:**
            - 📊 **Metadata Filtering** - Filter by page, position, content type
            - 🔮 **HyDE** - Hypothetical Document Embeddings for better retrieval
            - 🔀 **Hybrid Search** - Combine semantic + keyword (BM25)
            - 🎯 **Reranking** - Cross-encoder for precision
            - 🕸️ **GraphRAG** - Entity extraction and knowledge graphs

            Upload a PDF to begin!
            """)
    else:
        tabs = st.tabs(["💬 Ask", "📄 Chunks", "🔍 Search Lab", "🕸️ Knowledge Graph", "📝 Prompt Lab"])

        # TAB 1: Ask Questions
        with tabs[0]:
            st.markdown("### Ask a Question")

            # Metadata filters
            with st.expander("📊 Metadata Filters"):
                col1, col2 = st.columns(2)
                with col1:
                    pages = [c["page"] for c in st.session_state.chunks_meta]
                    min_page, max_page = min(pages), max(pages)
                    page_range = st.slider("Page Range", min_page, max_page, (min_page, max_page))
                with col2:
                    position_filter = st.multiselect("Position", ["start", "middle", "end"], default=["start", "middle", "end"])

            question = st.text_input("Your question:")

            if st.button("🔍 Get Answer", type="primary") and question:
                with st.spinner("Processing..."):
                    # Search based on mode
                    if search_mode == "hybrid":
                        results = st.session_state.rag.search_hybrid(question, top_k * 2, 0.5, page_range, use_hyde)
                        docs = results["documents"]
                    elif search_mode == "keyword":
                        results = st.session_state.rag.search_bm25(question, top_k * 2)
                        docs = results["documents"]
                    else:
                        results = st.session_state.rag.search_semantic(question, top_k * 2, page_range, use_hyde)
                        docs = results["documents"]

                    # Rerank if enabled
                    if use_reranking and docs:
                        reranked = st.session_state.rag.rerank(question, docs, top_k)
                        docs = [d for d, _, _ in reranked]
                        results["reranked"] = reranked
                    else:
                        docs = docs[:top_k]

                    # Generate answer
                    if docs:
                        answer, prompt = st.session_state.rag.generate_answer(question, docs)
                        st.session_state.last_answer = answer
                        st.session_state.last_prompt = prompt
                        st.session_state.last_results = results
                        st.session_state.last_docs = docs

            if st.session_state.last_answer:
                st.markdown("---")

                # Show HyDE if used
                if use_hyde and st.session_state.last_results and st.session_state.last_results.get("hyde_document"):
                    with st.expander("🔮 HyDE: Hypothetical Document Generated"):
                        st.markdown('<div class="hyde-box">', unsafe_allow_html=True)
                        st.markdown(st.session_state.last_results["hyde_document"])
                        st.markdown('</div>', unsafe_allow_html=True)
                        st.caption("This hypothetical answer was embedded and used for retrieval instead of your raw query.")

                st.markdown("### 💡 Answer")
                st.markdown(st.session_state.last_answer)

                st.markdown("### 📊 Retrieved Context")
                for i, doc in enumerate(st.session_state.get('last_docs', [])):
                    with st.expander(f"Chunk {i+1}"):
                        st.text(doc[:500] + "..." if len(doc) > 500 else doc)

                with st.expander("🔧 Full Prompt"):
                    st.code(st.session_state.last_prompt)

        # TAB 2: View Chunks
        with tabs[1]:
            st.markdown("### 📄 Document Chunks with Metadata")

            chunks = st.session_state.chunks_meta
            if chunks:
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Total Chunks", len(chunks))
                with col2:
                    st.metric("Avg Size", f"{sum(c['char_count'] for c in chunks)//len(chunks)} chars")
                with col3:
                    st.metric("Pages", f"{min(c['page'] for c in chunks)}-{max(c['page'] for c in chunks)}")
                with col4:
                    st.metric("With Numbers", sum(1 for c in chunks if c['has_numbers']))

                for i, chunk in enumerate(chunks[:50]):  # Limit display
                    meta_str = f"Page {chunk['page']} | {chunk['word_count']} words | {chunk['position']}"
                    if chunk['has_numbers']:
                        meta_str += " | 🔢"
                    if chunk['has_code']:
                        meta_str += " | 💻"
                    with st.expander(f"Chunk {i+1}: {meta_str}"):
                        st.text(chunk['text'])

        # TAB 3: Search Lab
        with tabs[2]:
            st.markdown("### 🔍 Search Laboratory")
            st.markdown("Compare different search strategies")

            lab_query = st.text_input("Test query:", key="lab_query")
            lab_k = st.slider("Results:", 1, 10, 5, key="lab_k")

            col1, col2, col3 = st.columns(3)

            with col1:
                if st.button("Semantic Search"):
                    results = st.session_state.rag.search_semantic(lab_query, lab_k)
                    st.markdown("**Semantic Results:**")
                    for i, (doc, sim) in enumerate(zip(results["documents"], results["similarities"])):
                        st.markdown(f"**#{i+1}** (sim: {sim:.3f})")
                        st.text(doc[:200] + "...")

            with col2:
                if st.button("BM25 Keyword"):
                    results = st.session_state.rag.search_bm25(lab_query, lab_k)
                    st.markdown("**BM25 Results:**")
                    for i, (doc, score) in enumerate(zip(results["documents"], results["scores"])):
                        st.markdown(f"**#{i+1}** (score: {score:.2f})")
                        st.text(doc[:200] + "...")

            with col3:
                if st.button("Hybrid (RRF)"):
                    results = st.session_state.rag.search_hybrid(lab_query, lab_k)
                    st.markdown("**Hybrid Results:**")
                    for i, (doc, score) in enumerate(zip(results["documents"], results["fusion_scores"])):
                        st.markdown(f"**#{i+1}** (fusion: {score:.4f})")
                        st.text(doc[:200] + "...")

        # TAB 4: Knowledge Graph
        with tabs[3]:
            st.markdown("### 🕸️ Knowledge Graph")

            kg = st.session_state.rag.knowledge_graph
            entities = kg.get_all_entities()
            relationships = kg.get_all_relationships()

            if not entities:
                st.info("No entities extracted yet. Enable 'Extract Knowledge Graph' when processing PDF.")
            else:
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Entities", len(entities))
                with col2:
                    st.metric("Relationships", len(relationships))

                # Entity list
                st.markdown("#### Entities")
                entity_types = {}
                for e in entities:
                    t = e.get("type", "UNKNOWN")
                    entity_types[t] = entity_types.get(t, 0) + 1

                for t, count in entity_types.items():
                    st.markdown(f"**{t}**: {count}")

                # Graph visualization
                if len(entities) > 0:
                    nodes, edges = kg.to_vis_js()
                    if nodes:
                        vis_html = f"""
                        <div id="graph" style="height: 400px; border: 1px solid #333; border-radius: 8px;"></div>
                        <script src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
                        <script>
                            var nodes = new vis.DataSet({json.dumps(nodes)});
                            var edges = new vis.DataSet({json.dumps(edges)});
                            var container = document.getElementById('graph');
                            var data = {{nodes: nodes, edges: edges}};
                            var options = {{
                                nodes: {{shape: 'dot', size: 16, font: {{size: 12, color: '#fff'}}}},
                                edges: {{font: {{size: 10, color: '#888'}}, arrows: 'to'}},
                                physics: {{stabilization: false}}
                            }};
                            var network = new vis.Network(container, data, options);
                        </script>
                        """
                        components.html(vis_html, height=450)

                # Entity search
                st.markdown("#### Entity Search")
                entity_query = st.text_input("Search by entity:")
                if entity_query and st.button("Search via Graph"):
                    results = st.session_state.rag.search_graph(entity_query, 5)
                    st.markdown("**Query entities detected:**")
                    st.json(results["query_entities"])
                    st.markdown("**Results:**")
                    for doc in results["documents"]:
                        st.text(doc[:300] + "...")

        # TAB 5: Prompt Lab
        with tabs[4]:
            st.markdown("### 📝 Prompt Lab")

            default_prompt = """Answer based ONLY on the context. If not found, say so.

Context:
{context}

Question: {question}

Answer:"""

            prompt_template = st.text_area("Prompt Template:", value=default_prompt, height=200)
            lab_q = st.text_input("Question:", key="prompt_lab_q")

            if st.button("🧪 Test", type="primary") and lab_q:
                results = st.session_state.rag.search_semantic(lab_q, 3)
                if results["documents"]:
                    answer, full_prompt = st.session_state.rag.generate_answer(lab_q, results["documents"], prompt_template)
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("**Prompt Sent:**")
                        st.code(full_prompt)
                    with col2:
                        st.markdown("**Response:**")
                        st.markdown(answer)


if __name__ == "__main__":
    main()
