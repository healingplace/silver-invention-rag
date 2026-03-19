@echo off
REM RAG System Setup Helper for Windows

echo.
echo 🔧 RAG System Setup Helper
echo.

REM Check Python version
echo Checking Python version...
for /f "tokens=2" %%i in ('python --version 2^>^&1') do set PYTHON_VERSION=%%i
echo Python Version: %PYTHON_VERSION%

REM Check if version is compatible (3.10+)
for /f "tokens=1,2 delims=." %%a in ("%PYTHON_VERSION%") do (
    if %%a LSS 3 (
        echo ❌ Error: Python 3.10+ required. You have %%a.%%b
        pause
        exit /b 1
    )
    if %%a EQU 3 if %%b LSS 10 (
        echo ❌ Error: Python 3.10+ required. You have %%a.%%b
        pause
        exit /b 1
    )
)

echo ✅ Python version OK
echo.

REM Create virtual environment
echo Creating virtual environment...
if exist venv (
    echo Virtual environment already exists. Skipping creation.
) else (
    python -m venv venv
    echo ✅ Virtual environment created
)

echo.
echo Activating virtual environment...
call venv\Scripts\activate.bat

echo.
echo Upgrading pip...
python -m pip install --upgrade pip

echo.
echo Installing dependencies...
pip install -r requirements.txt

if errorlevel 1 (
    echo.
    echo ❌ Installation failed
    echo Troubleshooting:
    echo 1. Ensure Python is 3.10+
    echo 2. Try: pip install --upgrade pip setuptools wheel
    echo 3. Try: pip install -r requirements.txt --no-cache-dir
    pause
    exit /b 1
)

echo.
echo ✅ Installation successful!
echo.
echo Next steps:
echo 1. Copy configuration: copy .env.example .env
echo 2. Create documents folder: mkdir documents
echo 3. Ingest documents: python scripts/ingest_documents.py --source ./documents
echo 4. Start API: python -m uvicorn rag_system.api:app --reload
echo.
pause
