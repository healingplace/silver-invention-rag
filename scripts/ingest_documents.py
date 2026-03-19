"""
Script to ingest documents from a directory.
Usage: python scripts/ingest_documents.py --source ./documents --batch-size 32
"""

import argparse
import logging
from pathlib import Path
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
    """Main ingestion function."""
    parser = argparse.ArgumentParser(
        description="Ingest documents from directory into RAG system"
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Path to document directory"
    )
    parser.add_argument(
        "--format",
        type=str,
        choices=['pdf', 'txt', 'docx', 'all'],
        default='all',
        help="File format to ingest"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for embedding generation"
    )
    
    args = parser.parse_args()
    
    # Verify source exists
    source_path = Path(args.source)
    if not source_path.exists():
        logger.error(f"Source directory not found: {args.source}")
        return 1
    
    # Load configuration
    config = load_config()
    logger.info(f"Configuration: {config.vector_store_type}")
    
    # Initialize components
    embeddings = create_embeddings(config.embeddings)
    chunker = create_chunker(config.chunking)
    vector_store = create_vector_store(config)
    retriever = create_retriever(vector_store, embeddings, config)
    ingestion_pipeline = DocumentIngestionPipeline(chunker, embeddings, config.embeddings)
    
    # Determine patterns
    patterns = None
    if args.format != 'all':
        if args.format == 'pdf':
            patterns = ['*.pdf']
        elif args.format == 'txt':
            patterns = ['*.txt', '*.md']
        elif args.format == 'docx':
            patterns = ['*.docx', '*.doc']
    else:
        patterns = ['*.txt', '*.pdf', '*.docx', '*.md']
    
    # Ingest documents
    logger.info(f"Starting ingestion from {args.source}")
    chunks = ingestion_pipeline.ingest_directory(
        directory_path=str(source_path),
        patterns=patterns,
        batch_size=args.batch_size
    )
    
    # Add to retriever
    retriever.add_chunks(chunks)
    
    # Get statistics
    stats = retriever.get_stats()
    logger.info(f"Ingestion complete. Total documents in store: {stats['document_count']}")
    
    return 0


if __name__ == "__main__":
    exit(main())
