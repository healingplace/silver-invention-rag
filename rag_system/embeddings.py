"""
Embeddings generation module.
Supports both local (Sentence-Transformers) and cloud (OpenAI) embeddings.
"""

import numpy as np
from typing import List, Union, Optional
from abc import ABC, abstractmethod
import logging

logger = logging.getLogger(__name__)


class EmbeddingProvider(ABC):
    """Abstract base class for embedding providers."""
    
    @abstractmethod
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            np.ndarray: Array of embeddings with shape (len(texts), embedding_dim)
        """
        pass
    
    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """Generate embedding for a single query.
        
        Args:
            query: Query string
            
        Returns:
            np.ndarray: Embedding vector
        """
        pass
    
    @property
    @abstractmethod
    def embedding_dim(self) -> int:
        """Get the embedding dimension."""
        pass


class LocalEmbeddings(EmbeddingProvider):
    """Local embeddings using Sentence-Transformers."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", cache_folder: Optional[str] = None):
        """Initialize local embeddings.
        
        Args:
            model_name: HuggingFace model identifier
            cache_folder: Cache folder for downloaded models
        """
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name, cache_folder=cache_folder)
            self._embedding_dim = self.model.get_sentence_embedding_dimension()
            self.model_name = model_name
            logger.info(f"Loaded local embedding model: {model_name} (dim: {self._embedding_dim})")
        except ImportError:
            raise ImportError("sentence-transformers not installed. Install with: pip install sentence-transformers")
    
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for multiple texts.
        
        Args:
            texts: List of text strings
            
        Returns:
            np.ndarray: Embeddings array
        """
        if not texts:
            return np.array([])
        
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        return embeddings
    
    def embed_query(self, query: str) -> np.ndarray:
        """Generate embedding for a query.
        
        Args:
            query: Query string
            
        Returns:
            np.ndarray: Query embedding
        """
        embedding = self.model.encode([query], convert_to_numpy=True)[0]
        return embedding
    
    @property
    def embedding_dim(self) -> int:
        """Get embedding dimension."""
        return self._embedding_dim


class OpenAIEmbeddings(EmbeddingProvider):
    """OpenAI embeddings provider."""
    
    def __init__(self, api_key: str, model: str = "text-embedding-3-small"):
        """Initialize OpenAI embeddings.
        
        Args:
            api_key: OpenAI API key
            model: Model to use (text-embedding-3-small or text-embedding-3-large)
        """
        try:
            import openai
            openai.api_key = api_key
            self.client = openai.OpenAI(api_key=api_key)
            self.model = model
            
            # Determine embedding dimension based on model
            self._embedding_dim = 1536 if "small" in model else 3072
            logger.info(f"Initialized OpenAI embeddings with model: {model}")
        except ImportError:
            raise ImportError("openai not installed. Install with: pip install openai")
    
    def embed_texts(self, texts: List[str], batch_size: int = 50) -> np.ndarray:
        """Generate embeddings for multiple texts.
        
        Args:
            texts: List of text strings
            batch_size: Batch size for API calls
            
        Returns:
            np.ndarray: Embeddings array
        """
        if not texts:
            return np.array([])
        
        embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            response = self.client.embeddings.create(
                input=batch,
                model=self.model
            )
            for item in response.data:
                embeddings.append(item.embedding)
        
        return np.array(embeddings)
    
    def embed_query(self, query: str) -> np.ndarray:
        """Generate embedding for a query.
        
        Args:
            query: Query string
            
        Returns:
            np.ndarray: Query embedding
        """
        response = self.client.embeddings.create(
            input=[query],
            model=self.model
        )
        return np.array(response.data[0].embedding)
    
    @property
    def embedding_dim(self) -> int:
        """Get embedding dimension."""
        return self._embedding_dim


class AzureOpenAIEmbeddings(EmbeddingProvider):
    """Azure OpenAI embeddings provider."""
    
    def __init__(self, api_key: str, endpoint: str, model: str = "text-embedding-3-small", api_version: str = "2024-02-01"):
        """Initialize Azure OpenAI embeddings.
        
        Args:
            api_key: Azure OpenAI API key
            endpoint: Azure OpenAI endpoint URL
            model: Model deployment name
            api_version: API version
        """
        try:
            from openai import AzureOpenAI
            self.client = AzureOpenAI(
                api_key=api_key,
                api_version=api_version,
                azure_endpoint=endpoint
            )
            self.model = model
            self._embedding_dim = 1536  # Adjust based on your model
            logger.info(f"Initialized Azure OpenAI embeddings with model: {model}")
        except ImportError:
            raise ImportError("openai not installed. Install with: pip install openai")
    
    def embed_texts(self, texts: List[str], batch_size: int = 50) -> np.ndarray:
        """Generate embeddings for multiple texts.
        
        Args:
            texts: List of text strings
            batch_size: Batch size for API calls
            
        Returns:
            np.ndarray: Embeddings array
        """
        if not texts:
            return np.array([])
        
        embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            response = self.client.embeddings.create(
                input=batch,
                model=self.model
            )
            for item in response.data:
                embeddings.append(item.embedding)
        
        return np.array(embeddings)
    
    def embed_query(self, query: str) -> np.ndarray:
        """Generate embedding for a query.
        
        Args:
            query: Query string
            
        Returns:
            np.ndarray: Query embedding
        """
        response = self.client.embeddings.create(
            input=[query],
            model=self.model
        )
        return np.array(response.data[0].embedding)
    
    @property
    def embedding_dim(self) -> int:
        """Get embedding dimension."""
        return self._embedding_dim


def create_embeddings(config) -> EmbeddingProvider:
    """Factory function to create embeddings provider.
    
    Args:
        config: EmbeddingsConfig object
        
    Returns:
        EmbeddingProvider: Appropriate embeddings provider instance
    """
    if config.use_local:
        return LocalEmbeddings(model_name=config.model_name)
    elif config.openai_api_key:
        return OpenAIEmbeddings(api_key=config.openai_api_key)
    else:
        raise ValueError("Must specify either USE_LOCAL_EMBEDDINGS=true or provide OPENAI_API_KEY")
