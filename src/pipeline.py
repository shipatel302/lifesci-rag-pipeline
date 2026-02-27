"""
pipeline.py
End-to-end RAG pipeline orchestrator for life sciences drug discovery Q&A.
Handles ingestion, preprocessing, embedding, indexing, retrieval, and generation.
Supports monitoring, logging, and evaluation hooks for MLOps compliance.
"""

import os
import json
import time
import logging
from datetime import datetime
from typing import List, Dict, Optional

from src.fetch_pubmed import fetch_drug_discovery_corpus, search_pubmed, fetch_abstracts
from src.preprocess import build_document_chunks, filter_low_quality
from src.embeddings import generate_embeddings, build_faiss_index, save_index, load_index, query_index
from src.generator import generate

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)


class LifeSciRAGPipeline:
    """
    Production-ready RAG pipeline for drug discovery literature Q&A.
    
    Features:
    - Automated PubMed ingestion with configurable queries
    - Sentence-level chunking with overlap for context preservation
    - FAISS vector index with cosine similarity retrieval
    - HuggingFace generative model with extractive fallback
    - Query logging and performance monitoring
    - Index persistence and hot-reload capability
    """
    
    def __init__(
        self,
        data_dir: str = "data",
        top_k: int = 5,
        chunk_size: int = 400,
        chunk_overlap: int = 80
    ):
        self.data_dir = data_dir
        self.top_k = top_k
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        self.index = None
        self.chunks = None
        self.metadatas = None
        self.is_ready = False
        
        # MLOps: query log for monitoring and feedback loop
        self.query_log: List[Dict] = []
        
        os.makedirs(data_dir, exist_ok=True)
        logger.info("LifeSciRAGPipeline initialized")
    
    # ------------------------------------------------------------------
    # INGESTION & INDEXING
    # ------------------------------------------------------------------
    
    def build_index(
        self,
        topics: Optional[List[str]] = None,
        max_per_topic: int = 50,
        custom_query: Optional[str] = None,
        max_custom: int = 100
    ) -> None:
        """
        Full pipeline: fetch → preprocess → embed → index → save.
        
        Args:
            topics: Drug discovery topic queries for PubMed
            max_per_topic: Articles per topic
            custom_query: Optional single custom PubMed query
            max_custom: Max articles for custom query
        """
        logger.info("=== BUILDING RAG INDEX ===")
        start = time.time()
        
        # Step 1: Data ingestion
        logger.info("Step 1/4: Ingesting PubMed abstracts")
        if custom_query:
            pmids = search_pubmed(custom_query, max_results=max_custom)
            articles = fetch_abstracts(pmids)
        else:
            articles = fetch_drug_discovery_corpus(topics, max_per_topic=max_per_topic)
        
        if not articles:
            raise ValueError("No articles fetched. Check query or network connection.")
        
        # Step 2: Preprocessing
        logger.info("Step 2/4: Preprocessing and chunking")
        chunks, metadatas = build_document_chunks(
            articles,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap
        )
        chunks, metadatas = filter_low_quality(chunks, metadatas)
        
        if not chunks:
            raise ValueError("No valid chunks after preprocessing.")
        
        # Step 3: Embedding
        logger.info("Step 3/4: Generating embeddings")
        embeddings = generate_embeddings(chunks)
        
        # Step 4: Indexing
        logger.info("Step 4/4: Building FAISS index and saving")
        self.index = build_faiss_index(embeddings)
        self.chunks = chunks
        self.metadatas = metadatas
        save_index(self.index, self.metadatas, self.chunks, self.data_dir)
        
        self.is_ready = True
        elapsed = round(time.time() - start, 1)
        logger.info(f"=== INDEX BUILT in {elapsed}s | {len(chunks)} chunks from {len(articles)} articles ===")
        
        # Save ingestion metadata for monitoring
        self._save_run_metadata(len(articles), len(chunks), elapsed)
    
    def load_index(self) -> None:
        """Load a pre-built index from disk (hot-reload without re-ingestion)."""
        self.index, self.metadatas, self.chunks = load_index(self.data_dir)
        self.is_ready = True
        logger.info("Index loaded from disk — pipeline ready")
    
    # ------------------------------------------------------------------
    # INFERENCE
    # ------------------------------------------------------------------
    
    def query(self, question: str, top_k: Optional[int] = None) -> Dict:
        """
        Run end-to-end RAG query: retrieve relevant chunks → generate answer.
        
        Args:
            question: Natural language drug discovery question
            top_k: Number of context chunks to retrieve (overrides default)
        
        Returns:
            Dict with answer, sources, method, latency, and retrieved context
        """
        if not self.is_ready:
            raise RuntimeError("Pipeline not ready. Call build_index() or load_index() first.")
        
        k = top_k or self.top_k
        t0 = time.time()
        
        # Retrieval
        retrieved = query_index(question, self.index, self.chunks, self.metadatas, top_k=k)
        
        # Generation
        result = generate(question, retrieved)
        result["latency_ms"] = round((time.time() - t0) * 1000, 1)
        result["retrieved_chunks"] = retrieved
        result["timestamp"] = datetime.utcnow().isoformat()
        
        # MLOps: log query for monitoring and feedback loop
        self._log_query(result)
        
        return result
    
    def batch_query(self, questions: List[str]) -> List[Dict]:
        """Run multiple queries and return aggregated results."""
        results = []
        for q in questions:
            logger.info(f"Processing: {q}")
            results.append(self.query(q))
        return results
    
    # ------------------------------------------------------------------
    # MONITORING & MLOPS
    # ------------------------------------------------------------------
    
    def _log_query(self, result: Dict) -> None:
        """
        Log query, answer, latency, and sources for monitoring and feedback loop.
        Simulates production MLOps observability.
        """
        log_entry = {
            "timestamp": result.get("timestamp"),
            "query": result.get("query"),
            "method": result.get("method"),
            "latency_ms": result.get("latency_ms"),
            "n_sources": len(result.get("sources", [])),
            "top_source_score": result["sources"][0]["score"] if result.get("sources") else None
        }
        self.query_log.append(log_entry)
        
        # Persist log for offline analysis and model retraining feedback
        log_path = os.path.join(self.data_dir, "query_log.jsonl")
        with open(log_path, "a") as f:
            f.write(json.dumps(log_entry) + "\n")
    
    def get_monitoring_summary(self) -> Dict:
        """
        Return summary statistics for pipeline monitoring dashboard.
        Covers latency distribution, query volume, and retrieval quality.
        """
        if not self.query_log:
            return {"message": "No queries logged yet"}
        
        latencies = [q["latency_ms"] for q in self.query_log if q.get("latency_ms")]
        scores = [q["top_source_score"] for q in self.query_log if q.get("top_source_score")]
        
        return {
            "total_queries": len(self.query_log),
            "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else None,
            "max_latency_ms": max(latencies) if latencies else None,
            "avg_top_score": round(sum(scores) / len(scores), 4) if scores else None,
            "index_size": self.index.ntotal if self.index else 0,
            "corpus_chunks": len(self.chunks) if self.chunks else 0
        }
    
    def _save_run_metadata(self, n_articles: int, n_chunks: int, elapsed: float) -> None:
        """Persist ingestion metadata for auditability and retraining tracking."""
        meta = {
            "timestamp": datetime.utcnow().isoformat(),
            "n_articles": n_articles,
            "n_chunks": n_chunks,
            "build_time_seconds": elapsed,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "embedding_model": "all-MiniLM-L6-v2",
            "generation_model": "google/flan-t5-large"
        }
        with open(os.path.join(self.data_dir, "run_metadata.json"), "w") as f:
            json.dump(meta, f, indent=2)
