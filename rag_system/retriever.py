"""
Retrieval module for searching and ranking documents.
Implements hybrid search and result reranking.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
from collections import Counter
import math

logger = logging.getLogger(__name__)


class BM25Retriever:
    """BM25 (Best Matching 25) implementation for keyword search."""
    
    def __init__(self, documents: List[str], k1: float = 1.5, b: float = 0.75):
        """Initialize BM25 retriever.
        
        Args:
            documents: List of document texts
            k1: Parameter controlling term frequency normalization
            b: Parameter controlling length normalization
        """
        self.k1 = k1
        self.b = b
        self.documents = documents
        self.inverted_index = {}
        self.doc_lengths = [len(doc.split()) for doc in documents]
        self.avg_doc_length = sum(self.doc_lengths) / len(self.doc_lengths) if documents else 0
        
        # Build inverted index
        for doc_id, doc in enumerate(documents):
            terms = self._tokenize(doc)
            for term in set(terms):
                if term not in self.inverted_index:
                    self.inverted_index[term] = []
                self.inverted_index[term].append((doc_id, terms.count(term)))
    
    def search(self, query: str, top_k: int = 5) -> List[Tuple[int, float]]:
        """Search for documents matching query.
        
        Args:
            query: Search query
            top_k: Number of results to return
            
        Returns:
            List of (doc_id, score) tuples
        """
        query_terms = self._tokenize(query)
        scores = {}
        
        for term in set(query_terms):
            if term in self.inverted_index:
                doc_freq = len(self.inverted_index[term])
                idf = math.log(1 + (len(self.documents) - doc_freq + 0.5) / (doc_freq + 0.5))
                
                for doc_id, term_freq in self.inverted_index[term]:
                    if doc_id not in scores:
                        scores[doc_id] = 0
                    
                    # BM25 formula
                    numerator = self.k1 * term_freq * (self.k1 + 1)
                    denominator = (
                        term_freq +
                        self.k1 * (1 - self.b + self.b * (self.doc_lengths[doc_id] / self.avg_doc_length))
                    )
                    
                    scores[doc_id] += idf * (numerator / denominator)
        
        # Sort by score and return top_k
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]
    
    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Tokenize text into lowercase terms."""
        return text.lower().split()


class Retriever:
    """Main retriever for hybrid search combining vector and keyword search."""
    
    def __init__(self, vector_store, embeddings, config):
        """Initialize retriever.
        
        Args:
            vector_store: Vector store instance
            embeddings: Embeddings provider
            config: RAG configuration
        """
        self.vector_store = vector_store
        self.embeddings = embeddings
        self.config = config.retriever
        self.documents = []  # Store all documents for BM25
        self.doc_id_to_chunk = {}  # Map doc IDs to chunks
    
    def add_chunks(self, chunks: List[Any]) -> None:
        """Add chunks to retriever.
        
        Args:
            chunks: List of Chunk objects
        """
        # Extend documents list instead of replacing (to support multiple ingestions)
        self.documents.extend([chunk.content for chunk in chunks])
        doc_ids = self.vector_store.add_documents(chunks)
        
        for doc_id, chunk in zip(doc_ids, chunks):
            self.doc_id_to_chunk[doc_id] = chunk
        
        logger.info(f"Added {len(chunks)} chunks to retriever (total: {len(self.documents)})")
    
    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        use_hybrid: bool = True
    ) -> List[Dict[str, Any]]:
        """Retrieve documents for a query.
        
        Args:
            query: Search query
            top_k: Number of results to return
            use_hybrid: Use hybrid search (vector + BM25)
            
        Returns:
            List of result dictionaries with content, metadata, and score
        """
        if use_hybrid and self.config.hybrid_search:
            return self._hybrid_retrieve(query, top_k)
        else:
            return self._vector_retrieve(query, top_k)
    
    def _vector_retrieve(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Vector-based retrieval.
        
        Args:
            query: Search query
            top_k: Number of results
            
        Returns:
            List of results
        """
        # Generate query embedding
        query_embedding = self.embeddings.embed_query(query)
        
        # Search vector store
        results = self.vector_store.search(query_embedding.tolist(), top_k=top_k)
        
        formatted_results = []
        for doc_id, score, metadata in results:
            result = {
                'id': doc_id,
                'content': metadata.get('text', ''),  # Full content (no truncation)
                'metadata': {k: v for k, v in metadata.items() if k != 'embedding' and k != 'text'},
                'score': float(score),
                'retrieval_method': 'vector'
            }
            formatted_results.append(result)
        
        return formatted_results
    
    def _hybrid_retrieve(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Hybrid retrieval combining vector and BM25 search.
        
        Args:
            query: Search query
            top_k: Number of results
            
        Returns:
            List of results
        """
        # Vector search
        query_embedding = self.embeddings.embed_query(query)
        vector_results = self.vector_store.search(query_embedding.tolist(), top_k=top_k * 2)
        
        # BM25 search
        bm25_retriever = BM25Retriever(self.documents)
        bm25_results = bm25_retriever.search(query, top_k=top_k * 2)
        
        # Fuse results using reciprocal rank fusion (RRF)
        fused_results = self._reciprocal_rank_fusion(vector_results, bm25_results, top_k)
        
        # Format results
        formatted_results = []
        for doc_id, score in fused_results:
            # Find result in vector search results for metadata
            metadata = None
            for v_id, v_score, v_meta in vector_results:
                if v_id == doc_id:
                    metadata = v_meta
                    break
            
            if metadata is None:
                metadata = {}
            
            result = {
                'id': doc_id,
                'content': metadata.get('text', ''),  # Full content (no truncation)
                'metadata': {k: v for k, v in metadata.items() if k != 'embedding' and k != 'text'},
                'score': float(score),
                'retrieval_method': 'hybrid'
            }
            formatted_results.append(result)
        
        return formatted_results
    
    def _reciprocal_rank_fusion(
        self,
        vector_results: List[Tuple],
        bm25_results: List[Tuple],
        top_k: int,
        k: int = 60
    ) -> List[Tuple[str, float]]:
        """Fuse rankings using reciprocal rank fusion.
        
        Args:
            vector_results: Vector search results
            bm25_results: BM25 search results
            top_k: Number of final results
            k: RRF parameter (typically 60)
            
        Returns:
            Fused and ranked results
        """
        fused_scores = {}
        
        # Process vector results
        for rank, (doc_id, score, _) in enumerate(vector_results):
            rrf_score = 1 / (k + rank + 1)
            if doc_id not in fused_scores:
                fused_scores[doc_id] = 0
            fused_scores[doc_id] += self.config.vector_weight * rrf_score
        
        # Process BM25 results
        for rank, (doc_id, score) in enumerate(bm25_results):
            rrf_score = 1 / (k + rank + 1)
            if doc_id not in fused_scores:
                fused_scores[doc_id] = 0
            fused_scores[doc_id] += self.config.bm25_weight * rrf_score
        
        # Sort and return top_k
        ranked = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]
    
    def rerank_results(
        self,
        query: str,
        results: List[Dict[str, Any]],
        top_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Rerank results using a cross-encoder model.
        
        Args:
            query: Search query
            results: Initial search results
            top_k: Number of results after reranking
            
        Returns:
            Reranked results
        """
        if not self.config.use_reranking:
            return results
        
        if top_k is None:
            top_k = len(results)
        
        try:
            from sentence_transformers import CrossEncoder
            
            # Load cross-encoder
            model = CrossEncoder(self.config.reranker_model)
            
            # Prepare pairs of (query, document)
            pairs = [[query, result['content']] for result in results]
            
            # Get reranking scores
            scores = model.predict(pairs)
            
            # Update scores and sort
            for i, result in enumerate(results):
                result['rerank_score'] = float(scores[i])
            
            # Sort by rerank score
            reranked = sorted(results, key=lambda x: x['rerank_score'], reverse=True)
            return reranked[:top_k]
        
        except ImportError:
            logger.warning("sentence-transformers not installed. Skipping reranking.")
            return results
        except Exception as e:
            logger.error(f"Error during reranking: {e}")
            return results
    
    def get_stats(self) -> Dict[str, Any]:
        """Get retriever statistics.
        
        Returns:
            Statistics dictionary
        """
        vector_stats = self.vector_store.get_stats()
        return {
            'document_count': len(self.documents),
            'vector_store': vector_stats,
            'hybrid_search': self.config.hybrid_search,
            'use_reranking': self.config.use_reranking,
        }


def create_retriever(vector_store, embeddings, config) -> Retriever:
    """Factory function to create retriever.
    
    Args:
        vector_store: Vector store instance
        embeddings: Embeddings provider
        config: RAG configuration
        
    Returns:
        Retriever instance
    """
    return Retriever(vector_store, embeddings, config)
