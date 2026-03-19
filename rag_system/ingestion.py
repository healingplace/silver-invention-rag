"""
Document ingestion module for processing various file formats.
"""

import os
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path
from abc import ABC, abstractmethod
from rag_system.chunking import Chunk

logger = logging.getLogger(__name__)


class DocumentLoader(ABC):
    """Abstract base class for document loaders."""
    
    @abstractmethod
    def load(self, file_path: str) -> str:
        """Load and extract text from a file.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Extracted text content
        """
        pass


class TextLoader(DocumentLoader):
    """Loader for plain text files."""
    
    def load(self, file_path: str) -> str:
        """Load text file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            logger.error(f"Error loading text file {file_path}: {e}")
            raise


class PDFLoader(DocumentLoader):
    """Loader for PDF files."""
    
    def load(self, file_path: str) -> str:
        """Load and extract text from PDF."""
        try:
            import PyPDF2
            text = []
            with open(file_path, 'rb') as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    text.append(page.extract_text())
            return '\n'.join(text)
        except ImportError:
            logger.error("PyPDF2 not installed. Install with: pip install PyPDF2")
            raise
        except Exception as e:
            logger.error(f"Error loading PDF file {file_path}: {e}")
            raise


class DocxLoader(DocumentLoader):
    """Loader for DOCX files."""
    
    def load(self, file_path: str) -> str:
        """Load and extract text from DOCX."""
        try:
            from docx import Document
            doc = Document(file_path)
            text = []
            for para in doc.paragraphs:
                if para.text.strip():
                    text.append(para.text)
            return '\n'.join(text)
        except ImportError:
            logger.error("python-docx not installed. Install with: pip install python-docx")
            raise
        except Exception as e:
            logger.error(f"Error loading DOCX file {file_path}: {e}")
            raise


class MarkdownLoader(DocumentLoader):
    """Loader for Markdown files."""
    
    def load(self, file_path: str) -> str:
        """Load markdown file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            logger.error(f"Error loading markdown file {file_path}: {e}")
            raise


class DocumentProcessor:
    """Processes documents: loading, validation, basic preprocessing."""
    
    def __init__(self):
        """Initialize document processor."""
        self.loaders = {
            'txt': TextLoader(),
            'text': TextLoader(),
            'pdf': PDFLoader(),
            'docx': DocxLoader(),
            'doc': DocxLoader(),
            'md': MarkdownLoader(),
            'markdown': MarkdownLoader(),
        }
    
    def load_document(self, file_path: str) -> str:
        """Load a document from file.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            Extracted document text
        """
        path = Path(file_path)
        
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        extension = path.suffix.lstrip('.').lower()
        
        if extension not in self.loaders:
            raise ValueError(f"Unsupported file format: {extension}")
        
        logger.info(f"Loading document: {file_path}")
        text = self.loaders[extension].load(file_path)
        logger.info(f"Successfully loaded {len(text)} characters from {file_path}")
        
        return text
    
    def load_directory(self, directory_path: str, patterns: Optional[List[str]] = None) -> Dict[str, str]:
        """Load all documents from a directory.
        
        Args:
            directory_path: Path to directory
            patterns: File patterns to load (e.g., ['*.pdf', '*.txt'])
            
        Returns:
            Dictionary mapping file paths to document text
        """
        if patterns is None:
            patterns = ['*.txt', '*.pdf', '*.docx', '*.md']
        
        documents = {}
        directory = Path(directory_path)
        
        for pattern in patterns:
            for file_path in directory.glob(pattern):
                try:
                    text = self.load_document(str(file_path))
                    documents[str(file_path)] = text
                except Exception as e:
                    logger.warning(f"Failed to load {file_path}: {e}")
        
        logger.info(f"Loaded {len(documents)} documents from {directory_path}")
        return documents
    
    @staticmethod
    def clean_text(text: str) -> str:
        """Basic text cleaning.
        
        Args:
            text: Raw text
            
        Returns:
            Cleaned text
        """
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        # Remove control characters
        text = ''.join(char for char in text if ord(char) >= 32 or char in '\n\t')
        
        return text
    
    @staticmethod
    def extract_metadata(file_path: str) -> Dict[str, Any]:
        """Extract metadata from a file.
        
        Args:
            file_path: Path to file
            
        Returns:
            Metadata dictionary
        """
        path = Path(file_path)
        
        metadata = {
            'file_path': str(path),
            'file_name': path.name,
            'file_size': path.stat().st_size,
            'file_type': path.suffix.lstrip('.').lower(),
            'created_at': path.stat().st_ctime,
            'modified_at': path.stat().st_mtime,
        }
        
        return metadata


class DocumentIngestionPipeline:
    """Complete pipeline for document ingestion and chunking."""
    
    def __init__(self, chunker, embeddings, embeddings_config):
        """Initialize ingestion pipeline.
        
        Args:
            chunker: Text chunker instance
            embeddings: Embeddings provider
            embeddings_config: Embeddings configuration
        """
        self.processor = DocumentProcessor()
        self.chunker = chunker
        self.embeddings = embeddings
        self.embeddings_config = embeddings_config
    
    def ingest_file(
        self,
        file_path: str,
        additional_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Chunk]:
        """Ingest a single file and return chunks with embeddings.
        
        Args:
            file_path: Path to file
            additional_metadata: Additional metadata to attach
            
        Returns:
            List of chunks with embeddings
        """
        # Load document
        text = self.processor.load_document(file_path)
        text = self.processor.clean_text(text)
        
        # Extract metadata
        metadata = self.processor.extract_metadata(file_path)
        if additional_metadata:
            metadata.update(additional_metadata)
        
        # Chunk text
        chunks = self.chunker.chunk(text, metadata)
        
        # Generate embeddings
        chunk_texts = [chunk.content for chunk in chunks]
        embeddings = self.embeddings.embed_texts(chunk_texts)
        
        # Attach embeddings to chunks
        for i, chunk in enumerate(chunks):
            chunk.metadata['embedding'] = embeddings[i].tolist()  # Convert to list for serialization
        
        logger.info(f"Ingested {file_path}: {len(chunks)} chunks created")
        return chunks
    
    def ingest_directory(
        self,
        directory_path: str,
        patterns: Optional[List[str]] = None,
        additional_metadata: Optional[Dict[str, Any]] = None,
        batch_size: int = 32
    ) -> List[Chunk]:
        """Ingest all documents from a directory.
        
        Args:
            directory_path: Path to directory
            patterns: File patterns to load
            additional_metadata: Additional metadata for all chunks
            batch_size: Batch size for embedding generation
            
        Returns:
            List of all chunks
        """
        # Load all documents
        documents = self.processor.load_directory(directory_path, patterns)
        
        all_chunks = []
        for file_path, text in documents.items():
            try:
                text = self.processor.clean_text(text)
                metadata = self.processor.extract_metadata(file_path)
                
                if additional_metadata:
                    metadata.update(additional_metadata)
                
                chunks = self.chunker.chunk(text, metadata)
                all_chunks.extend(chunks)
            except Exception as e:
                logger.error(f"Error processing {file_path}: {e}")
        
        # Generate embeddings in batches
        logger.info(f"Generating embeddings for {len(all_chunks)} chunks...")
        chunk_texts = [chunk.content for chunk in all_chunks]
        
        for i in range(0, len(chunk_texts), batch_size):
            batch_indices = range(i, min(i + batch_size, len(chunk_texts)))
            batch_texts = [chunk_texts[idx] for idx in batch_indices]
            batch_embeddings = self.embeddings.embed_texts(batch_texts)
            
            for j, idx in enumerate(batch_indices):
                all_chunks[idx].metadata['embedding'] = batch_embeddings[j].tolist()
            
            logger.info(f"Processed {min(i + batch_size, len(chunk_texts))}/{len(chunk_texts)} chunks")
        
        logger.info(f"Ingested directory: {len(all_chunks)} total chunks created")
        return all_chunks
    
    def ingest_text(
        self,
        text: str,
        document_name: str,
        additional_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Chunk]:
        """Ingest plain text string.
        
        Args:
            text: Text content
            document_name: Document identifier
            additional_metadata: Additional metadata
            
        Returns:
            List of chunks
        """
        text = self.processor.clean_text(text)
        
        metadata = {
            'document_name': document_name,
            'document_type': 'text',
        }
        if additional_metadata:
            metadata.update(additional_metadata)
        
        chunks = self.chunker.chunk(text, metadata)
        
        # Generate embeddings
        chunk_texts = [chunk.content for chunk in chunks]
        embeddings = self.embeddings.embed_texts(chunk_texts)
        
        for i, chunk in enumerate(chunks):
            chunk.metadata['embedding'] = embeddings[i].tolist()
        
        logger.info(f"Ingested text '{document_name}': {len(chunks)} chunks created")
        return chunks
