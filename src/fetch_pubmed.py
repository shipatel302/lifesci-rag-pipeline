"""
fetch_pubmed.py
Fetches PubMed abstracts via the NCBI E-utilities API (no API key required).
Supports querying by drug name, disease, or MeSH term.
"""

import requests
import xml.etree.ElementTree as ET
import time
import logging
from typing import List, Dict, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def search_pubmed(query: str, max_results: int = 100) -> List[str]:
    """
    Search PubMed and return list of PMIDs.
    
    Args:
        query: Search query (e.g., 'ABCA4 Stargardt disease drug therapy')
        max_results: Maximum number of article IDs to retrieve
    
    Returns:
        List of PubMed IDs (PMIDs)
    """
    logger.info(f"Searching PubMed for: '{query}' (max {max_results} results)")
    
    params = {
        "db": "pubmed",
        "term": query,
        "retmax": max_results,
        "retmode": "json",
        "sort": "relevance"
    }
    
    response = requests.get(f"{BASE_URL}/esearch.fcgi", params=params, timeout=30)
    response.raise_for_status()
    
    data = response.json()
    pmids = data.get("esearchresult", {}).get("idlist", [])
    logger.info(f"Found {len(pmids)} articles")
    return pmids


def fetch_abstracts(pmids: List[str], batch_size: int = 20) -> List[Dict]:
    """
    Fetch full abstracts for a list of PMIDs in batches.
    
    Args:
        pmids: List of PubMed IDs
        batch_size: Number of articles to fetch per API call
    
    Returns:
        List of article dicts with keys: pmid, title, abstract, authors, year, journal
    """
    articles = []
    
    for i in range(0, len(pmids), batch_size):
        batch = pmids[i:i + batch_size]
        logger.info(f"Fetching abstracts {i+1}-{min(i+batch_size, len(pmids))} of {len(pmids)}")
        
        params = {
            "db": "pubmed",
            "id": ",".join(batch),
            "retmode": "xml",
            "rettype": "abstract"
        }
        
        response = requests.get(f"{BASE_URL}/efetch.fcgi", params=params, timeout=60)
        response.raise_for_status()
        
        articles.extend(_parse_xml(response.text))
        time.sleep(0.34)  # NCBI rate limit: max 3 requests/second
    
    logger.info(f"Successfully fetched {len(articles)} abstracts")
    return articles


def _parse_xml(xml_text: str) -> List[Dict]:
    """Parse PubMed XML response into structured article dicts."""
    articles = []
    
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as e:
        logger.error(f"XML parse error: {e}")
        return articles
    
    for article in root.findall(".//PubmedArticle"):
        try:
            # PMID
            pmid_el = article.find(".//PMID")
            pmid = pmid_el.text if pmid_el is not None else "unknown"
            
            # Title
            title_el = article.find(".//ArticleTitle")
            title = title_el.text if title_el is not None else ""
            if title is None:
                title = ""
            
            # Abstract (may have multiple AbstractText sections)
            abstract_parts = article.findall(".//AbstractText")
            abstract = " ".join(
                (el.text or "") for el in abstract_parts if el.text
            ).strip()
            
            if not abstract:
                continue  # Skip articles without abstracts
            
            # Authors
            authors = []
            for author in article.findall(".//Author"):
                last = author.findtext("LastName", "")
                first = author.findtext("ForeName", "")
                if last:
                    authors.append(f"{last} {first}".strip())
            
            # Publication year
            year_el = article.find(".//PubDate/Year")
            year = year_el.text if year_el is not None else "unknown"
            
            # Journal
            journal_el = article.find(".//Journal/Title")
            journal = journal_el.text if journal_el is not None else ""
            
            articles.append({
                "pmid": pmid,
                "title": title,
                "abstract": abstract,
                "authors": authors[:3],  # First 3 authors
                "year": year,
                "journal": journal,
                "source": f"PubMed:{pmid}"
            })
        
        except Exception as e:
            logger.warning(f"Failed to parse article: {e}")
            continue
    
    return articles


def fetch_drug_discovery_corpus(
    topics: Optional[List[str]] = None,
    max_per_topic: int = 50
) -> List[Dict]:
    """
    Convenience function to build a drug discovery corpus from multiple topics.
    
    Args:
        topics: List of search queries. Defaults to key drug discovery topics.
        max_per_topic: Articles per topic
    
    Returns:
        Deduplicated list of article dicts
    """
    if topics is None:
        topics = [
            "ABCA4 Stargardt disease drug therapy",
            "retinal dystrophy gene therapy clinical trial",
            "drug discovery machine learning target identification",
            "CRISPR therapeutic retinal degeneration",
            "small molecule drug discovery phenotypic screening",
        ]
    
    all_articles = []
    seen_pmids = set()
    
    for topic in topics:
        pmids = search_pubmed(topic, max_results=max_per_topic)
        articles = fetch_abstracts(pmids)
        
        for article in articles:
            if article["pmid"] not in seen_pmids:
                seen_pmids.add(article["pmid"])
                all_articles.append(article)
    
    logger.info(f"Total unique articles in corpus: {len(all_articles)}")
    return all_articles
