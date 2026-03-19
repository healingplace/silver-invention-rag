"""
Vector store implementations for storing and retrieving embeddings.
Supports both Chroma (local) and Pinecone (cloud).
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
from abc import ABC, abstractmethod
import uuid

logger = logging.getLogger(__name__)


class VectorStore(ABC):
    """Abstract base class for vector stores."""
    
    @abstractmethod
    def add_documents(self, chunks, metadatas: Optional[List[Dict[str, Any]]] = None) -> List[str]:
        """Add documents to the vector store.
        
        Args:
            chunks: List of Chunk objects
            metadatas: List of metadata dictionaries
            
        Returns:
            List of document IDs
        """
        pass
    
    @abstractmethod
    def search(self, query_embedding: List[float], top_k: int = 4) -> List[Tuple[str, float, Dict[str, Any]]]:
        """Search for similar documents.
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            
        Returns:
            List of (document_id, similarity_score, metadata) tuples
        """
        pass
    
    @abstractmethod
    def delete(self, ids: List[str]) -> None:
        """Delete documents from the store.
        
        Args:
            ids: List of document IDs to delete
        """
        pass
    
    @abstractmethod
    def get_stats(self) -> Dict[str, Any]:
        """Get store statistics.
        
        Returns:
            Dictionary with store stats
        """
        pass


class ChromaVectorStore(VectorStore):
    """Local vector store using Chroma."""
    
    def __init__(self, persistent_directory: str = "./chroma_data", collection_name: str = "documents"):
        """Initialize Chroma vector store.
        
        Args:
            persistent_directory: Directory to persist data
            collection_name: Name of the collection
        """
        try:
            import chromadb
            self.client = chromadb.PersistentClient(path=persistent_directory)
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"}  # Use cosine similarity
            )
            logger.info(f"Initialized Chroma vector store at {persistent_directory}")
        except ImportError:
            raise ImportError("chromadb not installed. Install with: pip install chromadb")
    
    def add_documents(
        self,
        chunks,
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> List[str]:
        """Add chunks to Chroma.
        
        Args:
            chunks: List of Chunk objects
            metadatas: Optional custom metadatas
            
        Returns:
            List of IDs
        """
        ids = []
        embeddings = []
        documents = []
        collection_metadatas = []
        
        for i, chunk in enumerate(chunks):
            chunk_id = str(uuid.uuid4())
            ids.append(chunk_id)
            
            # Extract embedding and metadata
            metadata = chunk.metadata.copy()
            embedding = metadata.pop('embedding', None)
            
            embeddings.append(embedding)
            documents.append(chunk.content)
            
            # Use provided metadata or chunk metadata
            if metadatas and i < len(metadatas):
                collection_metadatas.append(metadatas[i])
            else:
                collection_metadatas.append(metadata)
        
        # Add to Chroma
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=collection_metadatas
        )
        
        logger.info(f"Added {len(ids)} documents to Chroma")
        return ids
    
    def search(
        self,
        query_embedding: List[float],
        top_k: int = 4,
        where: Optional[Dict[str, Any]] = None
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        """Search Chroma for similar documents.
        
        Args:
            query_embedding: Query embedding
            top_k: Number of results
            where: Metadata filter
            
        Returns:
            List of (id, distance, metadata) tuples
        """
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where
        )
        
        search_results = []
        if results['ids'] and len(results['ids']) > 0:
            for i in range(len(results['ids'][0])):
                doc_id = results['ids'][0][i]
                distance = results['distances'][0][i]
                # Chroma returns distances, convert to similarity (1 - distance for cosine)
                similarity = 1 - distance
                metadata = results['metadatas'][0][i] if results['metadatas'] else {}
                
                # Add the document content to metadata for retrieval
                if results['documents'] and results['documents'][0]:
                    if i < len(results['documents'][0]):
                        metadata['text'] = results['documents'][0][i]
                
                search_results.append((doc_id, similarity, metadata))
        
        return search_results
    
    def delete(self, ids: List[str]) -> None:
        """Delete documents from Chroma.
        
        Args:
            ids: Document IDs to delete
        """
        self.collection.delete(ids=ids)
        logger.info(f"Deleted {len(ids)} documents from Chroma")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get Chroma statistics.
        
        Returns:
            Statistics dictionary
        """
        count = self.collection.count()
        return {
            'store_type': 'chroma',
            'document_count': count,
            'collection_name': self.collection.name,
        }


class PineconeVectorStore(VectorStore):
    """Cloud vector store using Pinecone."""
    
    def __init__(self, api_key: str, environment: str, index_name: str, embedding_dim: int = 384):
        """Initialize Pinecone vector store.
        
        Args:
            api_key: Pinecone API key
            environment: Pinecone environment
            index_name: Name of the index
            embedding_dim: Embedding dimension
        """
        try:
            import pinecone
            pinecone.init(api_key=api_key, environment=environment)
            
            # Create or get index
            if index_name not in pinecone.list_indexes():
                pinecone.create_index(index_name, dimension=embedding_dim)
            
            self.index = pinecone.Index(index_name)
            logger.info(f"Initialized Pinecone index: {index_name}")
        except ImportError:
            raise ImportError("pinecone-client not installed. Install with: pip install pinecone-client")
        except Exception as e:
            logger.error(f"Error initializing Pinecone: {e}")
            raise
    
    def add_documents(
        self,
        chunks,
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> List[str]:
        """Add chunks to Pinecone.
        
        Args:
            chunks: List of Chunk objects
            metadatas: Optional custom metadatas
            
        Returns:
            List of IDs
        """
        vectors = []
        ids = []
        
        for i, chunk in enumerate(chunks):
            chunk_id = str(uuid.uuid4())
            ids.append(chunk_id)
            
            metadata = chunk.metadata.copy()
            embedding = metadata.pop('embedding', None)
            
            # Add document content to metadata (Pinecone has metadata size limits)
            # Store as much text as possible within Pinecone's limits
            metadata['text'] = chunk.content[:5000]  # Increased from 1000 to capture more context
            
            # Use provided metadata if available
            if metadatas and i < len(metadatas):
                metadata.update(metadatas[i])
            
            vectors.append((chunk_id, embedding, metadata))
        
        # Upsert to Pinecone (update or insert)
        self.index.upsert(vectors=vectors)
        
        logger.info(f"Added {len(ids)} documents to Pinecone")
        return ids
    
    def search(
        self,
        query_embedding: List[float],
        top_k: int = 4,
        where: Optional[Dict[str, Any]] = None
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        """Search Pinecone for similar documents.
        
        Args:
            query_embedding: Query embedding
            top_k: Number of results
            where: Metadata filter
            
        Returns:
            List of (id, similarity, metadata) tuples
        """
        try:
            results = self.index.query(
                query_embedding,
                top_k=top_k,
                include_metadata=True,
                filter=where
            )
            
            search_results = []
            for match in results['matches']:
                doc_id = match['id']
                similarity = match['score']
                metadata = match.get('metadata', {})
                search_results.append((doc_id, similarity, metadata))
            
            return search_results
        except Exception as e:
            logger.error(f"Error searching Pinecone: {e}")
            return []
    
    def delete(self, ids: List[str]) -> None:
        """Delete documents from Pinecone.
        
        Args:
            ids: Document IDs to delete
        """
        self.index.delete(ids)
        logger.info(f"Deleted {len(ids)} documents from Pinecone")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get Pinecone statistics.
        
        Returns:
            Statistics dictionary
        """
        try:
            stats = self.index.describe_index_stats()
            return {
                'store_type': 'pinecone',
                'document_count': stats.total_vector_count,
                'dimension': stats.dimension,
                'namespaces': stats.namespaces,
            }
        except Exception as e:
            logger.error(f"Error getting Pinecone stats: {e}")
            return {'store_type': 'pinecone', 'error': str(e)}


def create_vector_store(config) -> VectorStore:
    """Factory function to create vector store.
    
    Args:
        config: RAGConfig object
        
    Returns:
        VectorStore instance
    """
    if config.vector_store_type == "chroma":
        return ChromaVectorStore(
            persistent_directory=config.chroma.persistent_directory
        )
    elif config.vector_store_type == "pinecone":
        return PineconeVectorStore(
            api_key=config.pinecone.api_key,
            environment=config.pinecone.environment,
            index_name=config.pinecone.index_name,
            embedding_dim=config.embeddings.embedding_dim
        )
    else:
        raise ValueError(f"Unknown vector store type: {config.vector_store_type}")
