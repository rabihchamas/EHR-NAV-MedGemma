#!/usr/bin/env bash
#
# EHR-Nav Robust Startup Script
# One command to bring up Docker, Ollama, Backend, and Frontend.
# - Always kills stale backend/frontend before starting fresh
# - Skips Docker if containers are already healthy
# - Backend uses watchfiles for auto-reload on code changes
# - Frontend uses Next.js built-in HMR
#
# Usage: ./start.sh [--no-frontend] [--no-ollama] [--stop] [--status]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ── Config ──────────────────────────────────────────────────────────────
PID_FILE="/tmp/ehr-nav.pids"
BACKEND_LOG="/tmp/ehr-nav-backend.log"
FRONTEND_LOG="/tmp/ehr-nav-frontend.log"
DOCKER_TIMEOUT=180   # seconds to wait for Docker health
BACKEND_TIMEOUT=20
FRONTEND_TIMEOUT=20
OLLAMA_TIMEOUT=10

BACKEND_PORT=8000
FRONTEND_PORT=3000

# ── Colors ──────────────────────────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m'

# ── Helpers ─────────────────────────────────────────────────────────────
info()  { echo -e "${GREEN}[INFO]${NC}  $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
fail()  { echo -e "${RED}[FAIL]${NC}  $*"; }
step()  { echo -e "\n${CYAN}${BOLD}── $* ──${NC}"; }

die() {
    fail "$*"
    exit 1
}

# Resolve docker compose command (v2 preferred)
resolve_compose() {
    if docker compose version &>/dev/null; then
        COMPOSE="docker compose"
    elif command -v docker-compose &>/dev/null; then
        COMPOSE="docker-compose"
    else
        die "Neither 'docker compose' (v2) nor 'docker-compose' (v1) found."
    fi
}

save_pid() {
    echo "$1:$2" >> "$PID_FILE"
}

# Kill all processes listening on a given port
kill_port() {
    local port=$1

    # Check if anything is on this port
    if ! ss -tlnH "sport = :$port" 2>/dev/null | grep -q .; then
        return
    fi

    # Step 1: SIGTERM via fuser (finds and kills in one shot, handles child processes)
    info "Sending SIGTERM to processes on :${port}..."
    fuser -k -TERM "$port/tcp" 2>/dev/null || true
    sleep 2

    # Step 2: Check if port is free now
    if ! ss -tlnH "sport = :$port" 2>/dev/null | grep -q .; then
        return
    fi

    # Step 3: SIGKILL via fuser for anything still alive
    warn "Processes on :${port} survived SIGTERM, sending SIGKILL..."
    fuser -k -KILL "$port/tcp" 2>/dev/null || true
    sleep 2
}

# Kill tracked PIDs from PID file
kill_tracked_pids() {
    if [ -f "$PID_FILE" ]; then
        while IFS=: read -r name pid; do
            if kill -0 "$pid" 2>/dev/null; then
                kill "$pid" 2>/dev/null
                info "Stopped $name (PID $pid)"
            fi
        done < "$PID_FILE"
        rm -f "$PID_FILE"
    fi
}

# ── Parse flags ─────────────────────────────────────────────────────────
NO_FRONTEND=false
NO_OLLAMA=false
NO_DOCKER=false
DO_STOP=false
DO_STATUS=false

for arg in "$@"; do
    case "$arg" in
        --no-frontend) NO_FRONTEND=true ;;
        --no-ollama)   NO_OLLAMA=true ;;
        --no-docker)   NO_DOCKER=true ;;
        --mock)        NO_DOCKER=true; NO_OLLAMA=true ;;
        --stop)        DO_STOP=true ;;
        --status)      DO_STATUS=true ;;
        -h|--help)
            echo "Usage: ./start.sh [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --no-frontend   Skip frontend (API-only mode)"
            echo "  --no-ollama     Skip Ollama check"
            echo "  --no-docker     Skip Docker (OpenEMR) startup"
            echo "  --mock          Mock-only mode (skip Docker + Ollama)"
            echo "  --stop          Stop all EHR-Nav processes"
            echo "  --status        Show what's currently running"
            echo "  -h, --help      Show this help"
            exit 0
            ;;
        *) warn "Unknown flag: $arg (ignored)" ;;
    esac
done

# ── --status ────────────────────────────────────────────────────────────
if $DO_STATUS; then
    step "EHR-Nav Status"

    # Docker
    resolve_compose
    echo -e "\n${BOLD}Docker containers:${NC}"
    $COMPOSE ps 2>/dev/null || echo "  (docker compose not available)"

    # PIDs
    if [ -f "$PID_FILE" ]; then
        echo -e "\n${BOLD}Tracked processes:${NC}"
        while IFS=: read -r name pid; do
            if kill -0 "$pid" 2>/dev/null; then
                echo -e "  ${GREEN}$name${NC} (PID $pid) — running"
            else
                echo -e "  ${RED}$name${NC} (PID $pid) — dead"
            fi
        done < "$PID_FILE"
    else
        echo -e "\n  No PID file found (nothing started by start.sh)"
    fi

    # Ports
    echo -e "\n${BOLD}Service endpoints:${NC}"
    for pair in "OpenEMR:80" "Backend:${BACKEND_PORT}" "Frontend:${FRONTEND_PORT}" "Ollama:11434"; do
        IFS=: read -r svc port <<< "$pair"
        if ss -tlnH "sport = :$port" 2>/dev/null | grep -q .; then
            echo -e "  ${GREEN}$svc${NC} (:$port) — listening"
        else
            echo -e "  ${RED}$svc${NC} (:$port) — not listening"
        fi
    done
    exit 0
fi

# ── --stop ──────────────────────────────────────────────────────────────
if $DO_STOP; then
    step "Stopping EHR-Nav"

    # Kill tracked PIDs
    kill_tracked_pids

    # Also kill anything lingering on our ports
    info "Cleaning up port $BACKEND_PORT..."
    kill_port "$BACKEND_PORT"
    info "Cleaning up port $FRONTEND_PORT..."
    kill_port "$FRONTEND_PORT"

    # Stop Docker
    resolve_compose
    info "Stopping Docker containers..."
    $COMPOSE down 2>/dev/null
    info "All stopped."
    exit 0
fi

# ── Banner ──────────────────────────────────────────────────────────────
echo -e "${CYAN}${BOLD}"
echo "=============================================="
echo "         EHR-Nav Startup"
echo "=============================================="
echo -e "${NC}"

# ── Pre-flight checks ──────────────────────────────────────────────────
step "Pre-flight checks"

MISSING=()
command -v docker     &>/dev/null || MISSING+=("docker")
command -v node       &>/dev/null || MISSING+=("node")
command -v python3    &>/dev/null || MISSING+=("python3")

resolve_compose

if [ ${#MISSING[@]} -gt 0 ]; then
    die "Missing required tools: ${MISSING[*]}"
fi
info "docker, docker compose, node, python3 — OK"

if [ ! -d "venv" ]; then
    die "Python venv not found. Run setup.sh first."
fi
info "Python venv — OK"

# ── Kill stale backend/frontend ───────────────────────────────────────
step "Cleaning up old processes"

kill_tracked_pids

info "Killing any stale processes on :${BACKEND_PORT}..."
kill_port "$BACKEND_PORT"

if ! $NO_FRONTEND; then
    info "Killing any stale processes on :${FRONTEND_PORT}..."
    kill_port "$FRONTEND_PORT"
fi

# Clear Python bytecode cache (prevents stale module issues)
find "$SCRIPT_DIR/backend" -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
info "Cleared __pycache__"

rm -f "$PID_FILE"

# ── Port verification after cleanup ──────────────────────────────────
step "Port verification"

port_conflict=false
PORTS_TO_CHECK=("$BACKEND_PORT" "$FRONTEND_PORT")
if ! $NO_DOCKER; then
    PORTS_TO_CHECK=(80 443 "${PORTS_TO_CHECK[@]}")
fi
for port in "${PORTS_TO_CHECK[@]}"; do
    if ! ss -tlnH "sport = :$port" 2>/dev/null | grep -q .; then
        continue  # Port is free
    fi

    # Port is occupied — check if it's our Docker containers (80/443)
    case "$port" in
        80|443)
            if docker ps --format '{{.Names}}' 2>/dev/null | grep -q "ehr-nav-openemr"; then
                continue  # Our OpenEMR container owns this
            fi
            ;;
        "$BACKEND_PORT"|"$FRONTEND_PORT")
            # These should be free after cleanup above
            fail "Port $port is still occupied after cleanup:"
            echo "    $(ss -tlnpH "sport = :$port" 2>/dev/null | head -1)"
            port_conflict=true
            ;;
    esac
done

if $port_conflict; then
    die "Resolve port conflicts above before starting."
fi
info "All ports clear"

# ── Docker services ────────────────────────────────────────────────────
if $NO_DOCKER; then
    step "Docker services — skipped (mock mode)"
    info "Using mock EHR at http://localhost:${BACKEND_PORT}/mock-ehr/"
else
step "Docker services (MySQL + OpenEMR)"

# Function: wait for both containers to be healthy
wait_docker_healthy() {
    local elapsed=0
    local mysql_healthy=false openemr_healthy=false
    info "Waiting for containers to become healthy (up to ${DOCKER_TIMEOUT}s)..."
    while [ $elapsed -lt $DOCKER_TIMEOUT ]; do
        local ms=$($COMPOSE ps --format '{{.Health}}' mysql 2>/dev/null || echo "")
        local os=$($COMPOSE ps --format '{{.Health}}' openemr 2>/dev/null || echo "")
        [ "$ms" = "healthy" ] && mysql_healthy=true
        [ "$os" = "healthy" ] && openemr_healthy=true

        if $mysql_healthy && $openemr_healthy; then
            info "MySQL — healthy"
            info "OpenEMR — healthy"
            return 0
        fi

        if [ $((elapsed % 10)) -eq 0 ] && [ $elapsed -gt 0 ]; then
            local msg=""
            $mysql_healthy   && msg+="mysql:healthy " || msg+="mysql:waiting "
            $openemr_healthy && msg+="openemr:healthy " || msg+="openemr:waiting "
            echo -e "    ${elapsed}s — ${msg}"
        fi
        sleep 2
        elapsed=$((elapsed + 2))
    done
    return 1
}

# Function: verify OpenEMR can actually serve the login page (not just 302)
verify_openemr_works() {
    local http_code
    http_code=$(curl -sS -L -o /dev/null -w "%{http_code}" --max-time 15 http://localhost/openemr/ 2>/dev/null)
    [ "$http_code" = "200" ]
}

# Function: verify cross-container network (OpenEMR can reach MySQL)
verify_docker_network() {
    docker exec ehr-nav-openemr php -r "\$c=@new mysqli('mysql','openemr','openemr','openemr');if(\$c->connect_error){exit(1);}\$c->close();" 2>/dev/null
}

# Check if already healthy
mysql_status=$($COMPOSE ps --format '{{.Health}}' mysql 2>/dev/null || echo "")
openemr_status=$($COMPOSE ps --format '{{.Health}}' openemr 2>/dev/null || echo "")

if [ "$mysql_status" = "healthy" ] && [ "$openemr_status" = "healthy" ]; then
    info "Containers report healthy — verifying cross-container network..."
    if verify_docker_network && verify_openemr_works; then
        info "MySQL and OpenEMR verified working — skipping Docker startup"
    else
        warn "Containers healthy but network is stale (common after reboot)"
        warn "Recreating containers with fresh network..."
        $COMPOSE down 2>&1 | while read -r line; do echo "    $line"; done
        $COMPOSE up -d mysql openemr 2>&1 | while read -r line; do echo "    $line"; done
        if ! wait_docker_healthy; then
            fail "Containers failed to become healthy within ${DOCKER_TIMEOUT}s"
            $COMPOSE logs --tail=20 2>&1 | while read -r line; do echo "    $line"; done
            die "Fix Docker issues above and retry."
        fi
    fi
else
    info "Starting mysql + openemr containers..."
    $COMPOSE up -d mysql openemr 2>&1 | while read -r line; do echo "    $line"; done

    if ! wait_docker_healthy; then
        fail "Containers failed to become healthy within ${DOCKER_TIMEOUT}s"
        echo ""
        echo "  Last 20 lines of logs:"
        $COMPOSE logs --tail=20 2>&1 | while read -r line; do echo "    $line"; done
        die "Fix Docker issues above and retry."
    fi
fi

# Final verification: make sure login page actually loads
info "Verifying OpenEMR login page loads..."
openemr_ok=false
for i in $(seq 1 10); do
    if verify_openemr_works; then
        openemr_ok=true
        break
    fi
    sleep 3
done

if $openemr_ok; then
    info "OpenEMR login page — HTTP 200 OK"
else
    fail "OpenEMR containers are healthy but login page returns an error"
    echo "  Test: curl -L http://localhost/openemr/"
    echo "  This usually means the Docker network is broken."
    echo "  Try: docker compose down && ./start.sh"
    die "OpenEMR not usable."
fi
fi  # end NO_DOCKER check

# ── Ollama ──────────────────────────────────────────────────────────────
if ! $NO_OLLAMA; then
    step "Ollama (LLM)"

    if curl -sf http://localhost:11434/api/tags &>/dev/null; then
        info "Ollama already running"
    elif command -v ollama &>/dev/null; then
        info "Starting Ollama..."
        ollama serve &>/dev/null &
        ollama_pid=$!
        save_pid "ollama" "$ollama_pid"

        # Wait for it to come alive
        ollama_up=false
        for i in $(seq 1 $OLLAMA_TIMEOUT); do
            if curl -sf http://localhost:11434/api/tags &>/dev/null; then
                ollama_up=true
                break
            fi
            sleep 1
        done

        if $ollama_up; then
            info "Ollama started (PID $ollama_pid)"
        else
            warn "Ollama did not respond within ${OLLAMA_TIMEOUT}s — continuing without LLM"
            kill "$ollama_pid" 2>/dev/null || true
        fi
    else
        warn "Ollama binary not found — LLM features will be unavailable"
    fi
else
    info "Ollama — skipped (--no-ollama)"
fi

# ── Backend ─────────────────────────────────────────────────────────────
step "Backend (FastAPI + watchfiles)"

info "Starting uvicorn with watchfiles auto-reload..."
source venv/bin/activate
cd backend
# --reload uses watchfiles (auto-detected since it's installed)
# --reload-dir restricts watching to backend code only (not venv/node_modules)
python3 -m uvicorn main:app \
    --host 0.0.0.0 \
    --port "$BACKEND_PORT" \
    --reload \
    --reload-dir "$SCRIPT_DIR/backend" \
    > "$BACKEND_LOG" 2>&1 &
backend_pid=$!
cd "$SCRIPT_DIR"
save_pid "backend" "$backend_pid"

# Poll health
backend_up=false
for i in $(seq 1 $BACKEND_TIMEOUT); do
    if curl -sf http://localhost:${BACKEND_PORT}/health &>/dev/null; then
        backend_up=true
        break
    fi
    # Check if process died
    if ! kill -0 "$backend_pid" 2>/dev/null; then
        fail "Backend process died during startup"
        echo "  Last 30 lines of backend log:"
        tail -30 "$BACKEND_LOG" 2>/dev/null | while read -r line; do echo "    $line"; done
        die "Check $BACKEND_LOG for details."
    fi
    sleep 1
done

if $backend_up; then
    info "Backend started (PID $backend_pid) — watching $SCRIPT_DIR/backend for changes"
else
    fail "Backend failed to start within ${BACKEND_TIMEOUT}s"
    echo "  Last 30 lines of backend log:"
    tail -30 "$BACKEND_LOG" 2>/dev/null | while read -r line; do echo "    $line"; done
    die "Check $BACKEND_LOG for details."
fi

# ── Frontend ────────────────────────────────────────────────────────────
if ! $NO_FRONTEND; then
    step "Frontend (Next.js with HMR)"

    info "Starting Next.js dev server (built-in hot reload)..."
    cd frontend
    npm run dev > "$FRONTEND_LOG" 2>&1 &
    frontend_pid=$!
    cd "$SCRIPT_DIR"
    save_pid "frontend" "$frontend_pid"

    # Poll
    frontend_up=false
    for i in $(seq 1 $FRONTEND_TIMEOUT); do
        if curl -sf http://localhost:${FRONTEND_PORT} &>/dev/null; then
            frontend_up=true
            break
        fi
        # Check if process died
        if ! kill -0 "$frontend_pid" 2>/dev/null; then
            fail "Frontend process died during startup"
            echo "  Last 20 lines of frontend log:"
            tail -20 "$FRONTEND_LOG" 2>/dev/null | while read -r line; do echo "    $line"; done
            die "Check $FRONTEND_LOG for details."
        fi
        sleep 1
    done

    if $frontend_up; then
        info "Frontend started (PID $frontend_pid) — Next.js HMR active"
    else
        warn "Frontend not responding on :${FRONTEND_PORT} yet (may still be compiling)"
        warn "Check $FRONTEND_LOG for details"
    fi
else
    info "Frontend — skipped (--no-frontend)"
fi

# ── Success banner ──────────────────────────────────────────────────────
echo ""
echo -e "${GREEN}${BOLD}=============================================="
echo "           EHR-Nav is Ready!"
echo "==============================================${NC}"
echo ""
if $NO_DOCKER; then
    echo -e "  Mock EHR:  ${GREEN}http://localhost:${BACKEND_PORT}/mock-ehr/${NC}"
else
    echo -e "  OpenEMR:   ${GREEN}http://localhost/openemr/${NC}  (admin / pass)"
fi
echo -e "  Backend:   ${GREEN}http://localhost:${BACKEND_PORT}${NC}"
echo -e "  API Docs:  ${GREEN}http://localhost:${BACKEND_PORT}/docs${NC}"
if ! $NO_FRONTEND; then
    echo -e "  Frontend:  ${GREEN}http://localhost:${FRONTEND_PORT}${NC}"
fi
echo ""
echo -e "  ${BOLD}Auto-reload:${NC}"
echo -e "    Backend  → watchfiles monitoring ${CYAN}backend/**/*.py${NC}"
echo -e "    Frontend → Next.js HMR monitoring ${CYAN}frontend/src/**${NC}"
echo ""
echo -e "  Logs:  backend  → $BACKEND_LOG"
echo -e "         frontend → $FRONTEND_LOG"
echo -e "  PIDs:  $PID_FILE"
echo ""
echo "  Stop everything:  ./start.sh --stop"
echo "  Check status:     ./start.sh --status"
echo ""

# ── Graceful shutdown on Ctrl+C ────────────────────────────────────────
shutdown() {
    echo ""
    step "Shutting down EHR-Nav"

    # Kill tracked PIDs
    kill_tracked_pids

    # Also clean up ports in case PIDs drifted (uvicorn spawns child workers)
    kill_port "$BACKEND_PORT"
    kill_port "$FRONTEND_PORT"

    info "Background processes stopped. Docker containers left running."
    info "Run './start.sh --stop' to also stop Docker."
    exit 0
}

trap shutdown SIGINT SIGTERM

# Keep script alive so trap works
info "Press Ctrl+C to stop backend/frontend (Docker stays running)"
wait
