#!/bin/bash

set -e

echo "=============================================="
echo "       EHR-Nav Setup Script"
echo "  MedGemma-powered Clinical Documentation"
echo "=============================================="
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

print_status() {
    echo -e "${GREEN}[+]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[!]${NC} $1"
}

print_error() {
    echo -e "${RED}[x]${NC} $1"
}

# Check if running as root
if [ "$EUID" -eq 0 ]; then
    print_warning "Running as root. Consider using a non-root user."
fi

# Navigate to project directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo ""
echo "Step 1: Checking Dependencies"
echo "---------------------------------------------"

# Check Python
if command -v python3 &> /dev/null; then
    PYTHON_VERSION=$(python3 --version 2>&1 | cut -d' ' -f2)
    print_status "Python found: $PYTHON_VERSION"
else
    print_error "Python 3 not found. Please install Python 3.10+"
    exit 1
fi

# Check Node.js
if command -v node &> /dev/null; then
    NODE_VERSION=$(node --version)
    print_status "Node.js found: $NODE_VERSION"
else
    print_error "Node.js not found. Please install Node.js 18+"
    exit 1
fi

# Check Docker
if command -v docker &> /dev/null; then
    DOCKER_VERSION=$(docker --version)
    print_status "Docker found: $DOCKER_VERSION"
    
    # Check for Docker Compose V2 Plugin
    if docker compose version &> /dev/null; then
        COMPOSE_VERSION=$(docker compose version --short)
        print_status "Docker Compose V2 found: $COMPOSE_VERSION"
    else
        print_warning "Docker Compose V2 plugin not found."
        print_warning "Install it with: mkdir -p ~/.docker/cli-plugins/ && curl -SL https://github.com/docker/compose/releases/download/v2.24.5/docker-compose-linux-x86_64 -o ~/.docker/cli-plugins/docker-compose && chmod +x ~/.docker/cli-plugins/docker-compose"
    fi
else
    print_warning "Docker not found. OpenEMR container will not be available."
fi

# Check Ollama
if command -v ollama &> /dev/null; then
    print_status "Ollama found"
else
    print_warning "Ollama not installed. Installing is recommended."
    print_warning "Install from: https://ollama.ai"
fi

echo ""
echo "Step 2: Installing Python Dependencies"
echo "---------------------------------------------"

# Create virtual environment if it doesn't exist
# Use --upgrade-deps to ensure pip/setuptools/wheel are installed in the venv
if [ ! -d "venv" ]; then
    print_status "Creating Python virtual environment with upgraded build tools..."
    python3 -m venv --upgrade-deps venv
fi

# Activate virtual environment
source venv/bin/activate

# Upgrade pip and packaging tools inside the venv using python -m pip
print_status "Upgrading pip and packaging tools inside the venv..."
python -m pip install --upgrade pip setuptools wheel setuptools_scm packaging -q

# Install requirements
print_status "Installing Python dependencies..."
print_warning "If you get build errors for 'openai-whisper', install system packages first: ffmpeg, build-essential, python3-dev (Debian/Ubuntu: sudo apt-get install -y ffmpeg build-essential python3-dev libsndfile1)"
if pip install -r requirements.txt -q; then
    print_status "Python dependencies installed"
else
    print_warning "pip install -r requirements.txt failed. You can try installing system packages and re-running setup, or install 'openai-whisper' manually later."
    print_status "Attempting to install Playwright Python package so browser install can proceed..."
    if pip install playwright -q; then
        print_status "Playwright Python package installed"
    else
        print_warning "Failed to install Playwright Python package. Playwright browser install may fail."
    fi

    # Try installing all requirements except openai-whisper to let the rest of the project run
    if [ -f requirements-no-whisper.txt ]; then
        print_status "Attempting to install requirements without 'openai-whisper'..."
        if pip install -r requirements-no-whisper.txt -q; then
            print_status "Installed requirements excluding 'openai-whisper'"
        else
            print_warning "Failed to install requirements-no-whisper.txt. You may need to install dependencies manually."
        fi
    fi
fi

echo ""
echo "Step 3: Installing Playwright Browsers"
echo "---------------------------------------------"


print_status "Installing Playwright Chromium browser..."
# Use the python -m entrypoint which is available when playwright is installed in the venv
if python -m playwright install chromium; then
    print_status "Playwright browsers installed"
else
    print_warning "Playwright browser install failed or Playwright isn't available. You can run 'python -m pip install playwright' and then 'python -m playwright install chromium' manually."
fi

echo ""
echo "Step 4: Installing Frontend Dependencies"
echo "---------------------------------------------"

cd frontend

print_status "Installing npm packages..."
npm install

cd ..

print_status "Frontend dependencies installed"

echo ""
echo "Step 5: Pulling Ollama Models"
echo "---------------------------------------------"

if command -v ollama &> /dev/null; then
    # Check if Ollama is running
    if curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
        print_status "Ollama is running"

        print_status "Pulling MedGemma 4B model (this may take a while)..."
        ollama pull medgemma4b || print_warning "Failed to pull medgemma4b - you may need to pull it manually"

        print_status "Pulling Qwen 2.5 3B model for planning..."
        ollama pull qwen2.5:3b || print_warning "Failed to pull qwen2.5:3b - you may need to pull it manually"

    else
        print_warning "Ollama is not running. Start with 'ollama serve' and run:"
        echo "    ollama pull medgemma4b"
        echo "    ollama pull qwen2.5:3b"
    fi
else
    print_warning "Ollama not installed. Models need to be pulled manually."
fi

# echo ""
# echo "Step 6: Starting OpenEMR (Docker)"
# echo "---------------------------------------------"

# if command -v docker &> /dev/null && command -v docker-compose &> /dev/null; then
#     print_status "Starting OpenEMR and MySQL containers..."
#     sudo docker-compose up -d openemr mysql

#     print_status "Waiting for OpenEMR to initialize (this may take 1-2 minutes)..."

#     # Wait for OpenEMR to be ready
#     MAX_ATTEMPTS=60
#     ATTEMPT=0
#     while [ $ATTEMPT -lt $MAX_ATTEMPTS ]; do
#         if curl -s -o /dev/null -w "%{http_code}" http://localhost/openemr/ 2>/dev/null | grep -q "200\|302"; then
#             print_status "OpenEMR is ready!"
#             break
#         fi
#         ATTEMPT=$((ATTEMPT + 1))
#         echo -n "."
#         sleep 2
#     done
#     echo ""

#     if [ $ATTEMPT -eq $MAX_ATTEMPTS ]; then
#         print_warning "OpenEMR may still be initializing. Check docker logs."
#     fi
# else
#     print_warning "Docker or docker-compose not available. Skipping OpenEMR setup."
#     print_warning "You can manually set up OpenEMR and configure the URL in the app."
# fi

echo ""
echo "=============================================="
echo "             Setup Complete!"
echo "=============================================="
echo ""
echo "To start the application:"
echo ""
echo "  1. Start the backend:"
echo "     ${GREEN}cd backend && source ../venv/bin/activate && uvicorn main:app --reload${NC}"
echo ""
echo "  2. Start the frontend (in a new terminal):"
echo "     ${GREEN}cd frontend && npm run dev${NC}"
echo ""
echo "  3. Open your browser to:"
echo "     ${GREEN}http://localhost:3000${NC}"
echo ""
echo "OpenEMR is available at:"
echo "     ${GREEN}http://localhost/openemr${NC}"
echo "     Username: admin"
echo "     Password: pass"
echo ""
echo "Ollama models required:"
echo "     - medgemma4b (clinical analysis)"
echo "     - qwen2.5:3b (browser agent planning)"
echo ""
print_status "Happy documenting!"
