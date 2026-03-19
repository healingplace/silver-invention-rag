"""RAG System Package"""

__version__ = "1.0.0"
__author__ = "RAG Team"
__description__ = "Retrieval-Augmented Generation System with Document Ingestion and Vector Search"

from rag_system.config import load_config, get_config
from rag_system.embeddings import create_embeddings
from rag_system.chunking import create_chunker
from rag_system.vector_store import create_vector_store
from rag_system.retriever import create_retriever
from rag_system.ingestion import DocumentIngestionPipeline

__all__ = [
    "load_config",
    "get_config",
    "create_embeddings",
    "create_chunker",
    "create_vector_store",
    "create_retriever",
    "DocumentIngestionPipeline",
]
