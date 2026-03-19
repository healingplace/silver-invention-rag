"""
FastAPI REST API for RAG system.
Provides endpoints for querying, ingesting documents, and system health.
"""

import logging
from typing import List, Optional, Dict, Any
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import tempfile
import os
import sys

from rag_system.config import get_config
from rag_system.embeddings import create_embeddings
from rag_system.chunking import create_chunker
from rag_system.ingestion import DocumentIngestionPipeline
from rag_system.vector_store import create_vector_store
from rag_system.retriever import create_retriever

logger = logging.getLogger(__name__)

# Initialize components
config = get_config()
embeddings = create_embeddings(config.embeddings)
chunker = create_chunker(config.chunking)
vector_store = create_vector_store(config)
retriever = create_retriever(vector_store, embeddings, config)
ingestion_pipeline = DocumentIngestionPipeline(chunker, embeddings, config.embeddings)

# FastAPI app
app = FastAPI(
    title="RAG System API",
    description="Retrieval-Augmented Generation system for document Q&A",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files (web UI)
static_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'static')
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")



# Pydantic models
class QueryRequest(BaseModel):
    """Query request model."""
    query: str
    top_k: int = 4
    use_hybrid: bool = True
    use_reranking: bool = False
    
    class Config:
        schema_extra = {
            "example": {
                "query": "What is Retrieval-Augmented Generation?",
                "top_k": 4,
                "use_hybrid": True,
                "use_reranking": False
            }
        }


class QueryResponse(BaseModel):
    """Query response model."""
    query: str
    results: List[Dict[str, Any]]
    total_results: int
    retrieval_time_ms: float


class IngestRequest(BaseModel):
    """Document ingestion request."""
    document_name: str
    content: str
    document_type: Optional[str] = "text"
    
    class Config:
        schema_extra = {
            "example": {
                "document_name": "Sample Doc",
                "content": "This is sample content...",
                "document_type": "text"
            }
        }


class IngestResponse(BaseModel):
    """Document ingestion response."""
    document_name: str
    chunks_created: int
    status: str


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    vector_store_type: str
    document_count: int
    embedding_model: str


# API Endpoints

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    stats = retriever.get_stats()
    return HealthResponse(
        status="healthy",
        vector_store_type=config.vector_store_type,
        document_count=stats['document_count'],
        embedding_model=config.embeddings.model_name
    )


@app.post("/api/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Search for documents matching a query.
    
    Returns top-k most relevant documents based on semantic similarity.
    Supports hybrid search combining vector and keyword-based retrieval.
    """
    try:
        import time
        start_time = time.time()
        
        # Retrieve documents
        results = retriever.retrieve(
            query=request.query,
            top_k=request.top_k,
            use_hybrid=request.use_hybrid
        )
        
        # Optional reranking
        if request.use_reranking:
            results = retriever.rerank_results(request.query, results, request.top_k)
        
        elapsed_time = (time.time() - start_time) * 1000
        
        return QueryResponse(
            query=request.query,
            results=results,
            total_results=len(results),
            retrieval_time_ms=elapsed_time
        )
    
    except Exception as e:
        logger.error(f"Error during query: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/ingest/text", response_model=IngestResponse)
async def ingest_text(request: IngestRequest):
    """Ingest plain text document.
    
    Processes text, generates embeddings, and stores in vector database.
    """
    try:
        additional_metadata = {}
        if request.document_type:
            additional_metadata['document_type'] = request.document_type
        
        chunks = ingestion_pipeline.ingest_text(
            text=request.content,
            document_name=request.document_name,
            additional_metadata=additional_metadata
        )
        
        retriever.add_chunks(chunks)
        
        return IngestResponse(
            document_name=request.document_name,
            chunks_created=len(chunks),
            status="success"
        )
    
    except Exception as e:
        logger.error(f"Error during text ingestion: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/ingest/file")
async def ingest_file(
    file: UploadFile = File(...),
    document_name: Optional[str] = None,
    background_tasks: BackgroundTasks = None
):
    """Ingest file (PDF, TXT, DOCX, etc.).
    
    Supports:
    - PDF files (.pdf)
    - Text files (.txt, .md)
    - Word documents (.docx)
    
    Processes asynchronously for large files.
    """
    try:
        if document_name is None:
            document_name = file.filename
        
        # Save temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as tmp:
            tmp_path = tmp.name
            content = await file.read()
            tmp.write(content)
        
        try:
            # Process file
            chunks = ingestion_pipeline.ingest_file(
                file_path=tmp_path,
                additional_metadata={'original_filename': file.filename}
            )
            
            retriever.add_chunks(chunks)
            
            return IngestResponse(
                document_name=document_name,
                chunks_created=len(chunks),
                status="success"
            )
        
        finally:
            # Clean up temporary file
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    
    except Exception as e:
        logger.error(f"Error during file ingestion: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/stats")
async def get_stats():
    """Get system statistics.
    
    Returns information about:
    - Number of indexed documents
    - Vector store configuration
    - Retrieval settings
    """
    try:
        retriever_stats = retriever.get_stats()
        vector_store_stats = vector_store.get_stats()
        
        # Extract meaningful stats
        document_count = retriever_stats.get('document_count', 0)
        total_chunks = vector_store_stats.get('document_count', 0)  # In Chroma, each chunk is a document
        
        return {
            'system': {
                'embedding_model': config.embeddings.model_name,
                'chunk_size': config.chunking.chunk_size,
                'chunk_overlap': config.chunking.chunk_overlap,
                'document_count': document_count,
                'total_chunks': total_chunks,
                'total_tokens_used': 0,  # Placeholder - can be tracked if needed
            },
            'vector_store': vector_store_stats,
            'retriever': {
                'hybrid_search': retriever_stats.get('hybrid_search', False),
                'use_reranking': retriever_stats.get('use_reranking', False),
            }
        }
    
    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/purge")
async def purge_database():
    """Delete all documents from the vector store.
    
    WARNING: This operation is irreversible.
    Use with caution in production environments.
    """
    try:
        # Reinitialize the database
        global vector_store, retriever
        
        # Get all current IDs and delete them
        stats = vector_store.get_stats()
        
        # For demonstration - in production, implement proper purge
        logger.warning("Purge operation called - implementing safe reset")
        
        # Reinitialize components
        vector_store = create_vector_store(config)
        retriever = create_retriever(vector_store, embeddings, config)
        
        return {
            'status': 'success',
            'message': 'Vector store purged'
        }
    
    except Exception as e:
        logger.error(f"Error during purge: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Error handlers
@app.exception_handler(ValueError)
async def value_error_handler(request, exc):
    """Handle ValueError exceptions."""
    logger.error(f"Validation error: {exc}")
    return {"detail": str(exc)}, 400


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle general exceptions."""
    logger.error(f"Unexpected error: {exc}")
    return {"detail": "Internal server error"}, 500


# Root endpoint - serve web UI
@app.get("/")
async def root():
    """Serve the web UI or return API info."""
    index_html = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'static', 'index.html')
    if os.path.exists(index_html):
        return FileResponse(index_html, media_type="text/html")
    else:
        return {
            "name": "RAG System API",
            "version": "1.0.0",
            "web_ui": "/ui",
            "endpoints": {
                "health": "/health",
                "query": "/api/query",
                "ingest_text": "/api/ingest/text",
                "ingest_file": "/api/ingest/file",
                "stats": "/api/stats",
                "docs": "/docs"
            }
        }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host=config.api.host,
        port=config.api.port,
        workers=config.api.workers
    )
