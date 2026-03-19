FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for PDF and document processing
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY rag_system/ ./rag_system/
COPY scripts/ ./scripts/
COPY .env.example ./ 2>/dev/null || true

# Create non-root user for security
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

# Create directories for data
RUN mkdir -p /app/data /app/chroma_data && chown -R appuser:appuser /app/data /app/chroma_data

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV API_HOST=0.0.0.0
ENV API_PORT=8000

# Run API server
CMD ["python", "-m", "uvicorn", "rag_system.api:app", "--host", "0.0.0.0", "--port", "8000"]
