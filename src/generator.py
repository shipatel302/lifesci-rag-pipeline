"""
generator.py
Answer generation using HuggingFace Inference API (free tier).
Uses google/flan-t5-large for instruction-following Q&A — no API key required
for public models with the free HuggingFace Inference API.
Falls back to extractive summarization if the API is unavailable.
"""

import os
import logging
import requests
from typing import List, Dict, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Free HuggingFace Inference API
HF_API_URL = "https://api-inference.huggingface.co/models/google/flan-t5-large"
HF_TOKEN = os.environ.get("HF_TOKEN", "")  # Optional: set for higher rate limits


def build_prompt(query: str, context_chunks: List[Dict]) -> str:
    """
    Build a structured prompt from the query and retrieved context.
    Designed for instruction-following models like Flan-T5.
    
    Args:
        query: User's natural language question
        context_chunks: Retrieved chunks from FAISS with metadata
    
    Returns:
        Formatted prompt string
    """
    context_parts = []
    for i, item in enumerate(context_chunks, 1):
        meta = item["metadata"]
        source = f"[{i}] {meta.get('title', 'Unknown title')} ({meta.get('year', '')})"
        context_parts.append(f"{source}\n{item['chunk']}")
    
    context_text = "\n\n".join(context_parts)
    
    prompt = (
        f"You are a biomedical research assistant. "
        f"Answer the question using only the provided scientific abstracts. "
        f"Be specific and cite findings from the context.\n\n"
        f"Context:\n{context_text}\n\n"
        f"Question: {query}\n\n"
        f"Answer:"
    )
    return prompt


def generate_answer_hf_api(prompt: str, max_new_tokens: int = 300) -> str:
    """
    Generate answer via HuggingFace Inference API (free).
    
    Args:
        prompt: Formatted prompt string
        max_new_tokens: Maximum tokens to generate
    
    Returns:
        Generated answer string
    """
    headers = {"Content-Type": "application/json"}
    if HF_TOKEN:
        headers["Authorization"] = f"Bearer {HF_TOKEN}"
    
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": max_new_tokens,
            "temperature": 0.3,
            "do_sample": False,
            "repetition_penalty": 1.2
        },
        "options": {
            "wait_for_model": True
        }
    }
    
    try:
        response = requests.post(HF_API_URL, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        result = response.json()
        
        if isinstance(result, list) and result:
            generated = result[0].get("generated_text", "")
            # Strip prompt from response if model echoes it
            if "Answer:" in generated:
                generated = generated.split("Answer:")[-1].strip()
            return generated
        
        return "Unable to generate answer from model response."
    
    except requests.exceptions.Timeout:
        logger.warning("HF API timeout — falling back to extractive answer")
        return None
    except Exception as e:
        logger.warning(f"HF API error: {e} — falling back to extractive answer")
        return None


def extractive_answer(query: str, context_chunks: List[Dict]) -> str:
    """
    Fallback: return the most relevant retrieved chunk with source citation.
    Used when the generative model is unavailable.
    
    Args:
        query: User's question
        context_chunks: Retrieved chunks with scores
    
    Returns:
        Best matching chunk with citation
    """
    if not context_chunks:
        return "No relevant information found in the corpus."
    
    top = context_chunks[0]
    meta = top["metadata"]
    citation = f"\n\n[Source: {meta.get('title', 'Unknown')} — {meta.get('journal', '')} {meta.get('year', '')} | PubMed: {meta.get('pmid', '')}]"
    
    return f"{top['chunk']}{citation}"


def generate(
    query: str,
    context_chunks: List[Dict],
    use_api: bool = True
) -> Dict:
    """
    Main generation function. Tries HF Inference API, falls back to extractive.
    
    Args:
        query: User's natural language question
        context_chunks: Retrieved context chunks
        use_api: Whether to attempt HF API generation
    
    Returns:
        Dict with keys: answer, sources, method
    """
    sources = []
    for item in context_chunks:
        meta = item["metadata"]
        sources.append({
            "pmid": meta.get("pmid", ""),
            "title": meta.get("title", ""),
            "journal": meta.get("journal", ""),
            "year": meta.get("year", ""),
            "score": round(item["score"], 4)
        })
    
    answer = None
    method = "extractive"
    
    if use_api:
        prompt = build_prompt(query, context_chunks)
        answer = generate_answer_hf_api(prompt)
        if answer:
            method = "generative (flan-t5-large)"
    
    if not answer:
        answer = extractive_answer(query, context_chunks)
    
    return {
        "query": query,
        "answer": answer,
        "sources": sources,
        "method": method
    }
