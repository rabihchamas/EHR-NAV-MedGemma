# EHR-Nav: MedGemma-powered Clinical Documentation Agent

EHR-Nav is an AI-powered assistant designed to streamline clinical documentation by bridging the gap between clinical conversations and Electronic Health Record (EHR) systems. It uses voice transcription, clinical reasoning via MedGemma, and browser automation to navigate and populate EHR fields automatically.

## 🚀 Features

- **Voice Transcription**: Capture clinical encounters in real-time.
- **Clinical Reasoning**: Powered by **MedGemma 4B** (medgemma4b) for accurate clinical entity extraction and summarization.
- **Browser Navigator**: Intelligent agent using **Qwen 2.5 3B** and Playwright to interact with OpenEMR.
- **Real-time Interaction**: Next.js-based dashboard for clinicians to review and approve documentation steps.

## 📋 Prerequisites

Before you begin, ensure you have the following installed:

- **Python**: 3.10 or higher
- **Node.js**: 18 or higher (with npm)
- **Docker Engine & Docker Compose V2**: For running the OpenEMR instance
- **Ollama**: For running local LLMs

## ⚡ Quick Start

The easiest way to get started is by using the provided setup and run scripts:

1.  **Run Setup**: This script checks dependencies, installs Python and Node.js packages, and pulls required Ollama models.
    ```bash
    ./setup.sh
    ```
2.  **Start Application**: This script starts Ollama, spins up OpenEMR in Docker, and launches both the backend and frontend.
    ```bash
    ./run.sh
    ```

Once running, access the application at [http://localhost:3000](http://localhost:3000).

---

## 🛠️ Manual Installation

If you prefer to set up the components manually, follow these steps:

### 1. Backend Setup

```bash
# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Install Playwright browsers
playwright install chromium
```

### 2. Frontend Setup

```bash
cd frontend
npm install
cd ..
```

### 3. Local Model Setup (Ollama)

Ensure Ollama is running (`ollama serve`), then pull the required models:

```bash
ollama pull medgemma4b
ollama pull qwen2.5:3b
```

### 4. EHR Environment (Docker)

Start the OpenEMR instance used for testing:

```bash
docker compose up -d openemr mysql
```

---

## 🏃 Running the Project

If you are not using `run.sh`, you need to start the backend and frontend in separate terminals:

### Start Backend

```bash
cd backend
source ../venv/bin/activate
uvicorn main:app --reload --port 8000
```

### Start Frontend

```bash
cd frontend
npm run dev
```

## 🔐 Default Credentials

| Service        | URL                                                      | Credentials                 |
| :------------- | :------------------------------------------------------- | :-------------------------- |
| **EHR-Nav UI** | [http://localhost:3000](http://localhost:3000)           | N/A                         |
| **OpenEMR**    | [http://localhost/openemr/](http://localhost/openemr/)   | User: `admin`, Pass: `pass` |
| **API Docs**   | [http://localhost:8000/docs](http://localhost:8000/docs) | N/A                         |

## 🏗️ Architecture

- **Backend**: FastAPI, LangGraph, Playwright, Whisper (via OpenAI/Local).
- **Frontend**: Next.js, Tailwind CSS, Socket.io.
- **Models**: MedGemma 4B (medgemma4b), Qwen 2.5 3B (Browser Planning).
- **EHR Integration**: OpenEMR 7.0.2 via Playwright automation.

---

## ⚠️ Troubleshooting

### Docker Permission Denied

If you see a `Permission denied` error when running `docker compose` (common on Linux), you can fix it by adding your user to the `docker` group:

```bash
sudo usermod -aG docker $USER
# Log out and log back in for changes to take effect
```

Alternatively, for a quick fix in the current session:

```bash
sudo chmod 666 /var/run/docker.sock
```

### Common Docker Issues

#### 🛑 OpenEMR Returns "HTTP 500 Internal Server Error"

This usually happens when the OpenEMR container starts but cannot establish a connection with the MySQL database.

**Fix**: Ensure both containers are healthy and can communicate.

```bash
# Check container status
docker compose ps

# Check logs for connection errors
docker compose logs openemr | grep "mysqli_query"
```

#### 🌐 Network Isolation (Containers can't talk to each other)

Sometimes Docker networks get into a bad state where containers on the same bridge network cannot ping each other, causing database connection failures.

**Fix**: Recreate the containers and the network.

```bash
docker compose down
docker compose up -d
```

#### 🔄 Hanging Setup

If `run.sh` or `setup.sh` seems to hang during Docker initialization, it's often waiting for the database to become healthy. Check the MySQL logs to see if it's still initializing.

```bash
docker compose logs -f mysql
```

---

> [!NOTE]
> This project is designed for clinical research and demonstration purposes. Ensure compliance with local healthcare data regulations (e.g., HIPAA) before any real-world application.
