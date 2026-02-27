"""
preprocess.py
Cleans and chunks PubMed abstracts for embedding and retrieval.
Applies domain-aware chunking strategies for biomedical text.
"""

import re
import logging
from typing import List, Dict, Tuple

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def clean_text(text: str) -> str:
    """
    Clean biomedical text: normalize whitespace, remove HTML artifacts,
    standardize special characters.
    
    Args:
        text: Raw text string
    
    Returns:
        Cleaned text string
    """
    if not text:
        return ""
    
    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)
    
    # Remove non-printable characters
    text = re.sub(r"[^\x20-\x7E\n]", " ", text)
    
    # Fix common OCR/encoding artifacts
    text = text.replace("  ", " ").strip()
    
    return text


def chunk_text(
    text: str,
    chunk_size: int = 400,
    chunk_overlap: int = 80
) -> List[str]:
    """
    Split text into overlapping chunks for embedding.
    Uses sentence-aware splitting to preserve semantic units.
    
    Args:
        text: Input text to chunk
        chunk_size: Target chunk size in characters
        chunk_overlap: Overlap between consecutive chunks
    
    Returns:
        List of text chunks
    """
    if not text or len(text) < chunk_size:
        return [text] if text else []
    
    # Split on sentence boundaries
    sentences = re.split(r"(?<=[.!?])\s+", text)
    
    chunks = []
    current_chunk = []
    current_len = 0
    
    for sentence in sentences:
        sentence_len = len(sentence)
        
        if current_len + sentence_len > chunk_size and current_chunk:
            chunks.append(" ".join(current_chunk))
            
            # Overlap: keep last N chars worth of sentences
            overlap_chunk = []
            overlap_len = 0
            for s in reversed(current_chunk):
                if overlap_len + len(s) <= chunk_overlap:
                    overlap_chunk.insert(0, s)
                    overlap_len += len(s)
                else:
                    break
            current_chunk = overlap_chunk
            current_len = overlap_len
        
        current_chunk.append(sentence)
        current_len += sentence_len
    
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    
    return chunks


def build_document_chunks(
    articles: List[Dict],
    chunk_size: int = 400,
    chunk_overlap: int = 80
) -> Tuple[List[str], List[Dict]]:
    """
    Convert list of article dicts into flat list of text chunks with metadata.
    
    Args:
        articles: List of article dicts from fetch_pubmed
        chunk_size: Target chunk size in characters
        chunk_overlap: Overlap between chunks
    
    Returns:
        Tuple of (chunks, metadatas) where each chunk has a corresponding metadata dict
    """
    all_chunks = []
    all_metadatas = []
    
    for article in articles:
        # Build full text: title + abstract
        title = clean_text(article.get("title", ""))
        abstract = clean_text(article.get("abstract", ""))
        
        if not abstract:
            continue
        
        full_text = f"{title}. {abstract}" if title else abstract
        chunks = chunk_text(full_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        
        for i, chunk in enumerate(chunks):
            if not chunk.strip():
                continue
            
            all_chunks.append(chunk)
            all_metadatas.append({
                "pmid": article.get("pmid", ""),
                "title": title,
                "authors": ", ".join(article.get("authors", [])),
                "year": article.get("year", ""),
                "journal": article.get("journal", ""),
                "source": article.get("source", ""),
                "chunk_index": i,
                "total_chunks": len(chunks)
            })
    
    logger.info(f"Built {len(all_chunks)} chunks from {len(articles)} articles")
    return all_chunks, all_metadatas


def filter_low_quality(
    chunks: List[str],
    metadatas: List[Dict],
    min_length: int = 100
) -> Tuple[List[str], List[Dict]]:
    """
    Remove chunks that are too short or likely uninformative.
    
    Args:
        chunks: List of text chunks
        metadatas: Corresponding metadata list
        min_length: Minimum character length for a valid chunk
    
    Returns:
        Filtered (chunks, metadatas) tuple
    """
    filtered_chunks = []
    filtered_metas = []
    
    for chunk, meta in zip(chunks, metadatas):
        if len(chunk.strip()) >= min_length:
            filtered_chunks.append(chunk)
            filtered_metas.append(meta)
    
    removed = len(chunks) - len(filtered_chunks)
    logger.info(f"Filtered {removed} low-quality chunks. Remaining: {len(filtered_chunks)}")
    return filtered_chunks, filtered_metas
