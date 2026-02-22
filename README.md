# MongoDB LLM Analyst 🔬

Natural-language EDA, analysis & prediction over your MongoDB collection — powered by local Ollama models.

---

## Architecture

```
MongoDB ──► FastAPI backend ──► Ollama (llama3.2:3b + all-minilm:l6-v2)
                │
         React frontend (single HTML file, no build step)
```

---

## Quick Start

### 1. Pull Ollama models
```bash
ollama pull llama3.2:3b
ollama pull all-minilm:l6-v2
ollama serve          # runs on localhost:11434
```

### 2. Install Python dependencies
```bash
cd backend
pip install -r requirements.txt
```

### 3. Start the backend
```bash
cd backend
uvicorn main:app --reload --port 8000
```

### 4. Open the frontend
Just open `frontend/index.html` in your browser (no build step needed).

---

## Features

| Page | What it does |
|------|-------------|
| **Ask Anything** | Chat with your data — analysis, trends, SQL-like questions, explanations |
| **EDA Dashboard** | Auto-generates statistics, distributions, correlations, sample rows |
| **AI Narrative** | LLM writes a human-readable analysis report of your entire dataset |
| **Predict** | Describe what to predict → LLM writes + executes sklearn code |

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/connect` | Connect to MongoDB |
| GET  | `/eda` | Raw EDA JSON |
| GET  | `/eda/narrative` | EDA + LLM narrative |
| POST | `/ask` | Ask any question |
| POST | `/predict` | Run ML prediction |
| GET  | `/databases` | List DBs & collections |

---

## Config (backend/main.py)

```python
EMBED_MODEL = "all-minilm:l6-v2"
LLM_MODEL   = "llama3.2:3b"
OLLAMA_HOST = "http://localhost:11434"
```

---

## Notes

- **Prediction safety**: The `/predict` endpoint executes LLM-generated code using `exec()`. This is fine for local/trusted use. For production, run code in a sandboxed subprocess.
- **Large collections**: EDA fetches up to 5,000 documents; chat context uses up to 500. Adjust `context_limit` in queries.
- **Slow responses**: `llama3.2:3b` on CPU can take 30–90s for complex questions. Consider using GPU or a faster model.
