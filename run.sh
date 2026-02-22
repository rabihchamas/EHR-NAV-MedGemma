#!/bin/bash

# EHR-Nav Quick Start Script
# Starts both backend and frontend servers

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

echo -e "${CYAN}"
echo "=============================================="
echo "            EHR-Nav Quick Start"
echo "=============================================="
echo -e "${NC}"

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo -e "${YELLOW}Virtual environment not found. Please run setup.sh first.${NC}"
    exit 1
fi

# Function to cleanup on exit
cleanup() {
    echo ""
    echo -e "${YELLOW}Shutting down servers...${NC}"
    kill $BACKEND_PID 2>/dev/null || true
    kill $FRONTEND_PID 2>/dev/null || true
    exit 0
}

trap cleanup SIGINT SIGTERM

# Check if Ollama is running
echo -e "${GREEN}[1/4] Checking Ollama...${NC}"
if curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo "  Ollama is running"
else
    echo -e "${YELLOW}  Ollama is not running. Starting Ollama...${NC}"
    if command -v ollama &> /dev/null; then
        ollama serve &
        sleep 3
    else
        echo -e "${YELLOW}  Ollama not installed. Some features may not work.${NC}"
    fi
fi

# Check if OpenEMR is running
echo -e "${GREEN}[2/4] Checking OpenEMR...${NC}"
if curl -s -o /dev/null -w "%{http_code}" http://localhost/openemr/ 2>/dev/null | grep -q "200\|302"; then
    echo "  OpenEMR is running"
else
    echo -e "${YELLOW}  OpenEMR not detected. Starting Docker containers...${NC}"
    
    # Try to use 'docker compose' (v2) first, then fallback to 'docker-compose' (v1)
    if docker compose version &> /dev/null; then
        echo "  Using Docker Compose V2..."
        docker compose up -d openemr mysql
    elif command -v docker-compose &> /dev/null; then
        echo "  Using Docker Compose V1..."
        sudo docker-compose up -d openemr mysql
    else
        echo -e "${YELLOW}  Docker Compose not found. Please start OpenEMR manually.${NC}"
    fi

    echo "  Waiting for OpenEMR to initialize..."
    # Wait for up to 60 seconds for OpenEMR to become responsive
    for i in {1..60}; do
        if curl -s -o /dev/null -w "%{http_code}" http://localhost/openemr/ 2>/dev/null | grep -q "200\|302"; then
            echo -e "  ${GREEN}OpenEMR is ready!${NC}"
            break
        fi
        if [ $i -eq 60 ]; then
            echo -e "${YELLOW}  Timed out waiting for OpenEMR. Proceeding anyway, but it may not be ready.${NC}"
        fi
        sleep 1
    done
fi

# Start backend
echo -e "${GREEN}[3/4] Starting Backend Server...${NC}"
cd backend
source ../venv/bin/activate
uvicorn main:app --host 0.0.0.0 --port 8000 --reload &
BACKEND_PID=$!
cd ..

sleep 2

# Check if backend started
if ! kill -0 $BACKEND_PID 2>/dev/null; then
    echo -e "${YELLOW}Backend failed to start. Check the logs.${NC}"
    exit 1
fi
echo "  Backend running on http://localhost:8000"

# Start frontend
echo -e "${GREEN}[4/4] Starting Frontend Server...${NC}"
cd frontend
npm run dev &
FRONTEND_PID=$!
cd ..

sleep 3

echo ""
echo -e "${CYAN}=============================================="
echo "            EHR-Nav is Ready!"
echo "==============================================${NC}"
echo ""
echo -e "  Frontend:  ${GREEN}http://localhost:3000${NC}"
echo -e "  Backend:   ${GREEN}http://localhost:8000${NC}"
echo -e "  OpenEMR:   ${GREEN}http://localhost/openemr/${NC}"
echo -e "  API Docs:  ${GREEN}http://localhost:8000/docs${NC}"
echo ""
echo "  Press Ctrl+C to stop all servers"
echo ""

# Wait for processes
wait $BACKEND_PID $FRONTEND_PID
