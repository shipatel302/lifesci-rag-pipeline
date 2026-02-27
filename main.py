"""
main.py
CLI entry point for the LifeSci RAG Pipeline.

Usage:
    # Build index from default drug discovery topics
    python main.py --build

    # Build from custom PubMed query
    python main.py --build --query "KRAS inhibitor drug discovery 2023"

    # Interactive Q&A session
    python main.py --query-mode

    # Single question
    python main.py --ask "What are the current therapeutic approaches for ABCA4-associated Stargardt disease?"

    # Show monitoring summary
    python main.py --monitor
"""

import argparse
import json
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.pipeline import LifeSciRAGPipeline


def print_result(result: dict) -> None:
    """Pretty-print a query result."""
    print("\n" + "="*70)
    print(f"QUESTION: {result['query']}")
    print("="*70)
    print(f"\nANSWER [{result['method']}]:\n{result['answer']}")
    print(f"\nLatency: {result['latency_ms']} ms")
    print("\nSOURCES:")
    for i, src in enumerate(result["sources"], 1):
        print(f"  [{i}] {src['title'][:80]}...")
        print(f"      {src['journal']} ({src['year']}) | PubMed: {src['pmid']} | Score: {src['score']}")
    print("="*70)


def main():
    parser = argparse.ArgumentParser(
        description="LifeSci RAG Pipeline — Drug Discovery Q&A from PubMed"
    )
    parser.add_argument("--build", action="store_true", help="Build/rebuild the FAISS index")
    parser.add_argument("--query", type=str, help="PubMed query for index build (used with --build)")
    parser.add_argument("--max-articles", type=int, default=50, help="Max articles per topic")
    parser.add_argument("--ask", type=str, help="Single question to answer")
    parser.add_argument("--query-mode", action="store_true", help="Interactive Q&A session")
    parser.add_argument("--monitor", action="store_true", help="Show pipeline monitoring summary")
    parser.add_argument("--top-k", type=int, default=5, help="Number of retrieved chunks")
    parser.add_argument("--data-dir", type=str, default="data", help="Index storage directory")
    
    args = parser.parse_args()
    
    pipeline = LifeSciRAGPipeline(
        data_dir=args.data_dir,
        top_k=args.top_k
    )
    
    if args.build:
        print("Building index from PubMed...")
        pipeline.build_index(
            custom_query=args.query,
            max_per_topic=args.max_articles
        )
        print(f"\nIndex built successfully. Ready for queries.")
    
    elif args.ask:
        pipeline.load_index()
        result = pipeline.query(args.ask)
        print_result(result)
    
    elif args.query_mode:
        pipeline.load_index()
        print("\nLifeSci RAG Pipeline — Interactive Q&A")
        print("Type 'quit' to exit, 'monitor' to see stats\n")
        
        while True:
            try:
                question = input("Question: ").strip()
                if not question:
                    continue
                if question.lower() == "quit":
                    break
                if question.lower() == "monitor":
                    print(json.dumps(pipeline.get_monitoring_summary(), indent=2))
                    continue
                result = pipeline.query(question)
                print_result(result)
            except KeyboardInterrupt:
                print("\nExiting.")
                break
    
    elif args.monitor:
        pipeline.load_index()
        summary = pipeline.get_monitoring_summary()
        print(json.dumps(summary, indent=2))
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
