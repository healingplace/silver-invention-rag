"""
Configuration management for RAG system.
Loads environment variables and provides configuration objects.
"""

import os
from dataclasses import dataclass
from typing import Optional
from dotenv import load_dotenv


# Load .env file
load_dotenv()


@dataclass
class ChromaConfig:
    """Chroma vector store configuration."""
    persistent_directory: str = "./chroma_data"
    
    
@dataclass
class PineconeConfig:
    """Pinecone vector store configuration."""
    api_key: str = os.getenv("PINECONE_API_KEY", "")
    environment: str = os.getenv("PINECONE_ENV", "gcp-starter")
    index_name: str = os.getenv("PINECONE_INDEX", "rag-documents")
    

@dataclass
class EmbeddingsConfig:
    """Embeddings configuration."""
    use_local: bool = os.getenv("USE_LOCAL_EMBEDDINGS", "true").lower() == "true"
    model_name: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")  # Light and fast
    openai_api_key: Optional[str] = os.getenv("OPENAI_API_KEY")
    embedding_dim: int = 384 if model_name == "all-MiniLM-L6-v2" else 1536
    

@dataclass
class ChunkingConfig:
    """Text chunking configuration."""
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1024"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "100"))
    separators: list = None
    
    def __post_init__(self):
        if self.separators is None:
            self.separators = ["\n\n", "\n", " ", ""]


@dataclass
class RetrieverConfig:
    """Retriever configuration."""
    top_k: int = 4
    hybrid_search: bool = True
    bm25_weight: float = 0.5  # Weight for BM25 results in hybrid search
    vector_weight: float = 0.5  # Weight for vector search results
    use_reranking: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@dataclass
class APIConfig:
    """API server configuration."""
    host: str = os.getenv("API_HOST", "0.0.0.0")
    port: int = int(os.getenv("API_PORT", "8000"))
    workers: int = int(os.getenv("API_WORKERS", "4"))
    debug: bool = os.getenv("DEBUG", "false").lower() == "true"
    max_request_size: int = 10 * 1024 * 1024  # 10 MB
    

@dataclass
class RAGConfig:
    """Main RAG system configuration."""
    vector_store_type: str = os.getenv("VECTOR_STORE_TYPE", "chroma")  # 'chroma' or 'pinecone'
    chroma: ChromaConfig = None
    pinecone: PineconeConfig = None
    embeddings: EmbeddingsConfig = None
    chunking: ChunkingConfig = None
    retriever: RetrieverConfig = None
    api: APIConfig = None
    
    # Metadata
    batch_size: int = int(os.getenv("BATCH_SIZE", "32"))
    enable_monitoring: bool = os.getenv("ENABLE_MONITORING", "true").lower() == "true"
    instrumentation_key: Optional[str] = os.getenv("INSTRUMENTATION_KEY")
    
    def __post_init__(self):
        if self.chroma is None:
            self.chroma = ChromaConfig()
        if self.pinecone is None:
            self.pinecone = PineconeConfig()
        if self.embeddings is None:
            self.embeddings = EmbeddingsConfig()
        if self.chunking is None:
            self.chunking = ChunkingConfig()
        if self.retriever is None:
            self.retriever = RetrieverConfig()
        if self.api is None:
            self.api = APIConfig()
            
        # Validate configuration
        self._validate()
    
    def _validate(self):
        """Validate configuration."""
        if self.vector_store_type not in ["chroma", "pinecone"]:
            raise ValueError(f"Invalid vector_store_type: {self.vector_store_type}")
        
        if self.vector_store_type == "pinecone" and not self.pinecone.api_key:
            raise ValueError("PINECONE_API_KEY is required when using Pinecone")
        
        if not self.embeddings.use_local and not self.embeddings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when not using local embeddings")


def load_config() -> RAGConfig:
    """Load and return the RAG configuration.
    
    Returns:
        RAGConfig: Configured RAG system settings
    """
    return RAGConfig()


# Global configuration instance
_config: Optional[RAGConfig] = None


def get_config() -> RAGConfig:
    """Get the global configuration instance.
    
    Returns:
        RAGConfig: Global configuration
    """
    global _config
    if _config is None:
        _config = load_config()
    return _config
