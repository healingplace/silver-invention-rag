"""
Script to test RAG system with example queries.
Usage: python scripts/test_query.py --query "What is RAG?"
"""

import argparse
import logging
import json
from rag_system.config import load_config
from rag_system.embeddings import create_embeddings
from rag_system.chunking import create_chunker
from rag_system.vector_store import create_vector_store
from rag_system.retriever import create_retriever
from rag_system.ingestion import DocumentIngestionPipeline

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main query test function."""
    parser = argparse.ArgumentParser(description="Test RAG system")
    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="Query string to test"
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Number of results to retrieve"
    )
    parser.add_argument(
        "--no-hybrid",
        action="store_true",
        help="Disable hybrid search"
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="Enable result reranking"
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config()
    logger.info(f"Vector Store Type: {config.vector_store_type}")
    
    # Initialize components
    embeddings = create_embeddings(config.embeddings)
    vector_store = create_vector_store(config)
    retriever = create_retriever(vector_store, embeddings, config)
    
    # Get stats
    stats = retriever.get_stats()
    logger.info(f"Documents in store: {stats['document_count']}")
    
    if stats['document_count'] == 0:
        logger.warning("No documents in vector store. Ingest documents first:")
        logger.warning("  python scripts/ingest_documents.py --source ./documents")
        return 1
    
    # Execute query
    logger.info(f"Executing query: {args.query}")
    results = retriever.retrieve(
        query=args.query,
        top_k=args.top_k,
        use_hybrid=not args.no_hybrid
    )
    
    # Optional reranking
    if args.rerank:
        logger.info("Reranking results...")
        results = retriever.rerank_results(args.query, results)
    
    # Print results
    print(f"\n{'='*80}")
    print(f"Query: {args.query}")
    print(f"Results: {len(results)}")
    print(f"{'='*80}\n")
    
    for i, result in enumerate(results, 1):
        print(f"[{i}] Score: {result['score']:.4f}")
        print(f"    Method: {result['retrieval_method']}")
        print(f"    Content: {result['content'][:200]}...")
        print(f"    Metadata: {json.dumps(result['metadata'], indent=6)}")
        print()
    
    return 0


if __name__ == "__main__":
    exit(main())
