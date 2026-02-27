"""
embeddings.py
Generates dense vector embeddings using HuggingFace sentence-transformers
and builds a FAISS index for efficient similarity search.
Uses 'all-MiniLM-L6-v2' — fast, free, no API key required.
"""

import os
import pickle
import logging
import numpy as np
from typing import List, Dict, Tuple, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Lazy imports to avoid slow startup
_model = None
_faiss = None


def _get_model():
    """Lazy-load the sentence transformer model."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        logger.info("Loading embedding model: all-MiniLM-L6-v2")
        _model = SentenceTransformer("all-MiniLM-L6-v2")
        logger.info("Model loaded successfully")
    return _model


def _get_faiss():
    """Lazy-load FAISS."""
    global _faiss
    if _faiss is None:
        import faiss
        _faiss = faiss
    return _faiss


def generate_embeddings(
    texts: List[str],
    batch_size: int = 64,
    show_progress: bool = True
) -> np.ndarray:
    """
    Generate normalized L2 embeddings for a list of texts.
    
    Args:
        texts: List of text strings to embed
        batch_size: Encoding batch size
        show_progress: Whether to show progress bar
    
    Returns:
        numpy array of shape (n_texts, embedding_dim)
    """
    model = _get_model()
    logger.info(f"Generating embeddings for {len(texts)} texts...")
    
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        normalize_embeddings=True  # Normalize for cosine similarity via inner product
    )
    
    logger.info(f"Embeddings shape: {embeddings.shape}")
    return embeddings.astype(np.float32)


def build_faiss_index(embeddings: np.ndarray) -> "faiss.Index":
    """
    Build an optimized FAISS index for fast nearest-neighbor search.
    Uses IndexFlatIP (inner product) for cosine similarity with normalized vectors.
    
    Args:
        embeddings: numpy array of shape (n_docs, embedding_dim)
    
    Returns:
        FAISS index with all embeddings added
    """
    faiss = _get_faiss()
    dim = embeddings.shape[1]
    
    logger.info(f"Building FAISS index (dim={dim}, n_docs={len(embeddings)})")
    
    # Use IVF index for large corpora, Flat for smaller ones
    if len(embeddings) > 10000:
        n_clusters = min(int(np.sqrt(len(embeddings))), 256)
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, n_clusters, faiss.METRIC_INNER_PRODUCT)
        index.train(embeddings)
    else:
        index = faiss.IndexFlatIP(dim)
    
    index.add(embeddings)
    logger.info(f"Index built with {index.ntotal} vectors")
    return index


def save_index(
    index,
    metadatas: List[Dict],
    chunks: List[str],
    save_dir: str = "data"
) -> None:
    """
    Persist FAISS index and associated metadata to disk.
    
    Args:
        index: FAISS index object
        metadatas: List of metadata dicts corresponding to each chunk
        chunks: Original text chunks
        save_dir: Directory to save files
    """
    faiss = _get_faiss()
    os.makedirs(save_dir, exist_ok=True)
    
    faiss.write_index(index, os.path.join(save_dir, "faiss_index.bin"))
    
    with open(os.path.join(save_dir, "metadatas.pkl"), "wb") as f:
        pickle.dump(metadatas, f)
    
    with open(os.path.join(save_dir, "chunks.pkl"), "wb") as f:
        pickle.dump(chunks, f)
    
    logger.info(f"Index and metadata saved to '{save_dir}/'")


def load_index(save_dir: str = "data") -> Tuple:
    """
    Load FAISS index and metadata from disk.
    
    Args:
        save_dir: Directory containing saved files
    
    Returns:
        Tuple of (index, metadatas, chunks)
    """
    faiss = _get_faiss()
    
    index = faiss.read_index(os.path.join(save_dir, "faiss_index.bin"))
    
    with open(os.path.join(save_dir, "metadatas.pkl"), "rb") as f:
        metadatas = pickle.load(f)
    
    with open(os.path.join(save_dir, "chunks.pkl"), "rb") as f:
        chunks = pickle.load(f)
    
    logger.info(f"Loaded index with {index.ntotal} vectors from '{save_dir}/'")
    return index, metadatas, chunks


def query_index(
    query: str,
    index,
    chunks: List[str],
    metadatas: List[Dict],
    top_k: int = 5
) -> List[Dict]:
    """
    Embed a query and retrieve the top-k most similar chunks.
    
    Args:
        query: Natural language question
        index: FAISS index
        chunks: Stored text chunks
        metadatas: Stored metadata
        top_k: Number of results to return
    
    Returns:
        List of result dicts with keys: chunk, metadata, score
    """
    model = _get_model()
    
    query_embedding = model.encode(
        [query], normalize_embeddings=True
    ).astype(np.float32)
    
    scores, indices = index.search(query_embedding, top_k)
    
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        results.append({
            "chunk": chunks[idx],
            "metadata": metadatas[idx],
            "score": float(score)
        })
    
    return results
