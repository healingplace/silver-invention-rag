"""
Text chunking strategies for document processing.
"""

import re
from typing import List, Optional, Dict, Any
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """Represents a chunk of text with metadata."""
    content: str
    metadata: Dict[str, Any]
    start_pos: int = 0
    end_pos: int = 0
    chunk_id: Optional[str] = None
    
    def __post_init__(self):
        """Set end_pos if not provided."""
        if self.end_pos == 0:
            self.end_pos = self.start_pos + len(self.content)


class TextChunker:
    """Abstract base class for text chunking strategies."""
    
    def chunk(self, text: str, metadata: Dict[str, Any]) -> List[Chunk]:
        """Chunk text into smaller pieces.
        
        Args:
            text: Text to chunk
            metadata: Metadata to attach to chunks
            
        Returns:
            List of Chunk objects
        """
        raise NotImplementedError


class RecursiveCharacterChunker(TextChunker):
    """Recursive chunking strategy that preserves semantic boundaries."""
    
    def __init__(
        self,
        chunk_size: int = 1024,
        chunk_overlap: int = 100,
        separators: Optional[List[str]] = None,
        length_function: callable = len
    ):
        """Initialize recursive character chunker.
        
        Args:
            chunk_size: Target size of chunks (in characters)
            chunk_overlap: Number of overlapping characters between chunks
            separators: List of separators to try (in order)
            length_function: Function to calculate text length
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.length_function = length_function
        self.separators = separators or ["\n\n", "\n", ".", " ", ""]
    
    def chunk(self, text: str, metadata: Dict[str, Any]) -> List[Chunk]:
        """Split text recursively using separators.
        
        Args:
            text: Text to chunk
            metadata: Metadata for chunks
            
        Returns:
            List of chunks
        """
        return self._split_text(text, self.separators, metadata)
    
    def _split_text(
        self,
        text: str,
        separators: List[str],
        metadata: Dict[str, Any]
    ) -> List[Chunk]:
        """Recursively split text using separators.
        
        Args:
            text: Text to split
            separators: List of separators to try
            metadata: Metadata for chunks
            
        Returns:
            List of chunks
        """
        if not separators:
            separators = [""]
        
        good_splits = []
        separator = separators[-1]
        
        for i, s in enumerate(separators):
            if s == "":
                splits = [text]
                break
            
            if s in text:
                splits = text.split(s)
                separator = s
                break
        else:
            splits = [text]
        
        # Now go merging things, recursively splitting longer texts
        good_splits = []
        for s in splits:
            if self.length_function(s) < self.chunk_size:
                good_splits.append(s)
            else:
                if good_splits:
                    merged_text = self._merge_splits(good_splits, separator, metadata)
                    good_splits = merged_text
                
                other_info = self._split_text(s, separators[separators.index(separator) + 1:], metadata)
                good_splits.extend(other_info)
        
        if good_splits:
            return self._merge_splits(good_splits, separator, metadata)
        return []
    
    def _merge_splits(
        self,
        splits: List[str],
        separator: str,
        metadata: Dict[str, Any]
    ) -> List[Chunk]:
        """Merge splits into chunks with overlap.
        
        Args:
            splits: List of text splits
            separator: Separator used for splits
            metadata: Metadata for chunks
            
        Returns:
            List of Chunk objects
        """
        separator_len = self.length_function(separator)
        
        good_splits = []
        for s in splits:
            if self.length_function(s) < self.chunk_size:
                good_splits.append(s)
            else:
                if good_splits:
                    merged = self._merge_and_create_chunks(
                        good_splits, separator, metadata
                    )
                    return merged
                
                # Split this large split further
                other_info = self._split_text(s, self.separators, metadata)
                return other_info
        
        if good_splits:
            return self._merge_and_create_chunks(
                good_splits, separator, metadata
            )
        
        return []
    
    def _merge_and_create_chunks(
        self,
        splits: List[str],
        separator: str,
        metadata: Dict[str, Any]
    ) -> List[Chunk]:
        """Create final chunks with overlap from splits.
        
        Args:
            splits: List of splits
            separator: Separator between splits
            metadata: Metadata for chunks
            
        Returns:
            List of Chunk objects
        """
        separator_len = self.length_function(separator)
        good_splits = []
        current_chunk = []
        total_len = 0
        
        for s in splits:
            s_len = self.length_function(s)
            
            if total_len + s_len + (separator_len if current_chunk else 0) <= self.chunk_size:
                current_chunk.append(s)
                total_len += s_len + (separator_len if len(current_chunk) > 1 else 0)
            else:
                if current_chunk:
                    doc = separator.join(current_chunk)
                    good_splits.append(doc)
                
                # Create overlap
                while (
                    total_len > self.chunk_overlap
                    or (
                        total_len + s_len + (separator_len if current_chunk else 0) > self.chunk_size
                        and total_len > 0
                    )
                ):
                    total_len -= self.length_function(current_chunk[0]) + (
                        separator_len if len(current_chunk) > 1 else 0
                    )
                    current_chunk = current_chunk[1:]
                
                current_chunk.append(s)
                total_len += s_len + (separator_len if len(current_chunk) > 1 else 0)
        
        if current_chunk:
            doc = separator.join(current_chunk)
            good_splits.append(doc)
        
        # Create Chunk objects with position tracking
        chunks = []
        position = 0
        for split in good_splits:
            chunk = Chunk(
                content=split,
                metadata=metadata,
                start_pos=position,
                end_pos=position + len(split)
            )
            chunks.append(chunk)
            position += len(split) + len(separator)
        
        return chunks


class SemanticChunker(TextChunker):
    """Chunker that uses semantic similarity to determine boundaries."""
    
    def __init__(
        self,
        embeddings,
        threshold: float = 0.5,
        chunk_size: int = 1024
    ):
        """Initialize semantic chunker.
        
        Args:
            embeddings: Embeddings provider
            threshold: Similarity threshold for keeping chunks together
            chunk_size: Target chunk size
        """
        self.embeddings = embeddings
        self.threshold = threshold
        self.chunk_size = chunk_size
    
    def chunk(self, text: str, metadata: Dict[str, Any]) -> List[Chunk]:
        """Split text based on semantic boundaries.
        
        Args:
            text: Text to chunk
            metadata: Metadata for chunks
            
        Returns:
            List of chunks
        """
        sentences = self._split_sentences(text)
        
        if len(sentences) <= 1:
            return [Chunk(content=text, metadata=metadata)]
        
        # Get embeddings for sentences
        sentence_embeddings = self.embeddings.embed_texts(sentences)
        
        # Find semantic boundaries
        chunks = []
        current_chunk = [sentences[0]]
        current_length = len(sentences[0])
        
        for i in range(1, len(sentences)):
            # Calculate similarity between consecutive sentences
            similarity = self._cosine_similarity(
                sentence_embeddings[i - 1],
                sentence_embeddings[i]
            )
            
            # Check if we should start a new chunk
            if (current_length + len(sentences[i]) > self.chunk_size or
                similarity < self.threshold):
                if current_chunk:
                    chunk_text = " ".join(current_chunk)
                    chunks.append(Chunk(content=chunk_text, metadata=metadata))
                
                current_chunk = [sentences[i]]
                current_length = len(sentences[i])
            else:
                current_chunk.append(sentences[i])
                current_length += len(sentences[i])
        
        # Add remaining chunk
        if current_chunk:
            chunk_text = " ".join(current_chunk)
            chunks.append(Chunk(content=chunk_text, metadata=metadata))
        
        return chunks
    
    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        """Split text into sentences."""
        # Simple sentence splitting
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    @staticmethod
    def _cosine_similarity(a, b) -> float:
        """Calculate cosine similarity between two vectors."""
        import numpy as np
        magnitude_a = np.linalg.norm(a)
        magnitude_b = np.linalg.norm(b)
        
        if magnitude_a == 0 or magnitude_b == 0:
            return 0.0
        
        return np.dot(a, b) / (magnitude_a * magnitude_b)


def create_chunker(config) -> TextChunker:
    """Factory function to create text chunker.
    
    Args:
        config: ChunkingConfig object
        
    Returns:
        TextChunker: Configured chunker instance
    """
    return RecursiveCharacterChunker(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        separators=config.separators
    )
