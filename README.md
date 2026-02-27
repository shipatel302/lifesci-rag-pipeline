# LifeSci RAG Pipeline
### Retrieval-Augmented Generation for Drug Discovery Literature

A production-grade RAG pipeline that ingests PubMed abstracts and enables natural language Q&A over drug discovery and life sciences literature — using only **free, open-source tools** (no OpenAI API key required).

Built to demonstrate end-to-end ML pipeline development across data ingestion, preprocessing, embedding, vector indexing, generation, and MLOps monitoring.

---

## Architecture

```
PubMed API (NCBI)
      │
      ▼
fetch_pubmed.py        # Automated ingestion via E-utilities API
      │
      ▼
preprocess.py          # Sentence-aware chunking + quality filtering
      │
      ▼
embeddings.py          # HuggingFace sentence-transformers → FAISS index
      │
      ▼
generator.py           # HuggingFace Inference API (flan-t5-large) + extractive fallback
      │
      ▼
pipeline.py            # End-to-end orchestration + query logging + monitoring
```

**Stack:**
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (local, free)
- **Vector Store:** FAISS (IndexFlatIP / IVFFlat for cosine similarity)
- **LLM:** `google/flan-t5-large` via HuggingFace Inference API (free tier)
- **Data Source:** NCBI PubMed E-utilities API (no key required)

---

## Quickstart

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Build the index
```bash
# Default: fetches drug discovery abstracts across 5 curated topics
python main.py --build

# Custom PubMed query
python main.py --build --query "KRAS G12C inhibitor sotorasib clinical trial"
```

### 3. Ask questions
```bash
# Single question
python main.py --ask "What are the main therapeutic strategies for ABCA4-associated Stargardt disease?"

# Interactive Q&A session
python main.py --query-mode
```

### 4. Monitor pipeline
```bash
python main.py --monitor
```

---

## Example Queries

```
What gene therapy approaches are being investigated for retinal dystrophy?
Which small molecules have shown efficacy in ABCA4 Stargardt disease models?
What machine learning methods are being applied to drug target identification?
How is CRISPR being used in therapeutic development for inherited retinal diseases?
```

---

## MLOps Features

| Feature | Implementation |
|---|---|
| Data ingestion | NCBI E-utilities API with rate limiting and batch processing |
| Data quality | Sentence-aware chunking, length filtering, deduplication |
| Model training | Pre-trained embeddings (all-MiniLM-L6-v2), FAISS indexing |
| Index persistence | FAISS binary + pickle serialization with hot-reload |
| Query logging | JSONL append log with latency, source scores, timestamps |
| Monitoring | Latency distribution, retrieval score tracking, query volume |
| Feedback loop | Query log structured for offline retraining and evaluation |
| Fallback | Extractive answer when generative model unavailable |

---

## Life Sciences Context

This pipeline was built to support drug discovery workflows, specifically:

- **R&D literature mining:** Rapid synthesis of findings across therapeutic areas
- **Target identification:** Surface relevant mechanistic evidence from large corpora
- **Clinical trial intelligence:** Query trial outcomes and patient population data
- **Retinal disease focus:** Default corpus covers ABCA4/Stargardt, inherited retinal dystrophies, and gene therapy approaches — drawn from primary published literature

---

## Project Structure

```
lifesci-rag-pipeline/
├── src/
│   ├── fetch_pubmed.py    # PubMed ingestion via NCBI E-utilities
│   ├── preprocess.py      # Text cleaning and sentence-aware chunking
│   ├── embeddings.py      # HuggingFace embeddings + FAISS index management
│   ├── generator.py       # LLM answer generation with fallback
│   └── pipeline.py        # End-to-end orchestration and MLOps
├── data/                  # Index files (git-ignored)
├── main.py                # CLI entry point
├── requirements.txt
└── README.md
```

---

## Author

**Shivani Patel** — Bioinformatics Data Scientist  
M.S. Bioinformatics Data Science, University of Delaware  
[LinkedIn](https://linkedin.com/in/shivanip99) | [GitHub](https://github.com/shipatel302)
