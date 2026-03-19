#!/bin/bash

# RAG System Setup Helper for macOS/Linux

echo ""
echo "🔧 RAG System Setup Helper"
echo ""

# Check Python version
echo "Checking Python version..."
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python Version: $PYTHON_VERSION"

# Extract major and minor version
MAJOR=$(echo $PYTHON_VERSION | cut -d. -f1)
MINOR=$(echo $PYTHON_VERSION | cut -d. -f2)

# Check if version is 3.10+
if [ "$MAJOR" -lt 3 ] || ([ "$MAJOR" -eq 3 ] && [ "$MINOR" -lt 10 ]); then
    echo "❌ Error: Python 3.10+ required. You have $PYTHON_VERSION"
    exit 1
fi

echo "✅ Python version OK"
echo ""

# Create virtual environment
echo "Creating virtual environment..."
if [ -d "venv" ]; then
    echo "Virtual environment already exists. Skipping creation."
else
    python3 -m venv venv
    echo "✅ Virtual environment created"
fi

echo ""
echo "Activating virtual environment..."
source venv/bin/activate

echo ""
echo "Upgrading pip..."
python -m pip install --upgrade pip

echo ""
echo "Installing dependencies..."
pip install -r requirements.txt

if [ $? -ne 0 ]; then
    echo ""
    echo "❌ Installation failed"
    echo "Troubleshooting:"
    echo "1. Ensure Python is 3.10+"
    echo "2. Try: pip install --upgrade pip setuptools wheel"
    echo "3. Try: pip install -r requirements.txt --no-cache-dir"
    exit 1
fi

echo ""
echo "✅ Installation successful!"
echo ""
echo "Next steps:"
echo "1. Copy configuration: cp .env.example .env"
echo "2. Create documents folder: mkdir documents"
echo "3. Ingest documents: python scripts/ingest_documents.py --source ./documents"
echo "4. Start API: python -m uvicorn rag_system.api:app --reload"
echo ""
