"""
MongoDB LLM Analyst Backend  –  FAST edition
Run: uvicorn main:app --reload --port 8000

Speed optimisations
  • Streaming LLM responses  → user sees tokens as they arrive
  • Tiny prompt              → only 5 chunks, truncated to 200 chars each
  • Lean stats context       → top-5 numeric cols only
  • Larger embed batch       → 64 rows at a time
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional, Any, Generator
import json, re, io, sys, time

from pymongo import MongoClient
import pandas as pd
import numpy as np
from ollama import Client as OllamaClient

app = FastAPI(title="MongoDB LLM Analyst")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ── Config ────────────────────────────────────────────────────────────────────
EMBED_MODEL    = "all-minilm:l6-v2"
LLM_MODEL      = "llama3.2:3b"
OLLAMA_HOST    = "http://localhost:11434"
EMBED_BATCH    = 64       # rows per embedding batch (bigger = faster)
MAX_EMBED_ROWS = 2000     # cap for large collections

# ⚡ Speed knobs — reduce these to make LLM faster
TOP_K          = 5        # semantic chunks sent to LLM
MAX_CHUNK_LEN  = 200      # truncate each chunk to N chars
MAX_STATS_COLS = 4        # numeric columns included in stats context

ollama = OllamaClient(host=OLLAMA_HOST)

# ── State ────────────────────────────────────────────────────────────────────
_mongo_client: Optional[MongoClient] = None
_db_name: Optional[str]              = None
_collection_name: Optional[str]      = None

_embeddings: Optional[np.ndarray] = None
_chunks: list[str]                = []

_embed_status: dict = {
    "state": "idle", "progress": 0, "total": 0,
    "done": 0, "message": "", "elapsed": 0.0,
}

# ── Pydantic ──────────────────────────────────────────────────────────────────
class ConnectRequest(BaseModel):
    uri: str = "mongodb://localhost:27017"
    db_name: str
    collection_name: str

class QueryRequest(BaseModel):
    question: str

# ── Helpers ───────────────────────────────────────────────────────────────────

def get_collection():
    if _mongo_client is None:
        raise HTTPException(400, "Not connected.")
    return _mongo_client[_db_name][_collection_name]

def collection_to_df(limit: int = 2000) -> pd.DataFrame:
    docs = list(get_collection().find({}, {"_id": 0}).limit(limit))
    return pd.DataFrame(docs)

def row_to_text(row: dict) -> str:
    return " | ".join(f"{k}: {v}" for k, v in row.items())

def embed_text(text: str) -> np.ndarray:
    resp = ollama.embeddings(model=EMBED_MODEL, prompt=text)
    return np.array(resp["embedding"], dtype=np.float32)

def embed_texts_batch(texts: list[str]) -> np.ndarray:
    return np.stack([embed_text(t) for t in texts])

def cosine_sim(q: np.ndarray, M: np.ndarray) -> np.ndarray:
    q  = q / (np.linalg.norm(q) + 1e-10)
    n  = np.linalg.norm(M, axis=1, keepdims=True) + 1e-10
    return (M / n) @ q

def vector_search(question: str, top_k: int = TOP_K) -> list[str]:
    if _embeddings is None or not _chunks:
        return []
    sims = cosine_sim(embed_text(question), _embeddings)
    idx  = np.argsort(sims)[::-1][:top_k]
    # Truncate each chunk so the prompt stays small
    return [_chunks[i][:MAX_CHUNK_LEN] for i in idx]

def lean_stats(df: pd.DataFrame) -> str:
    """Compact stats string — only top numeric columns."""
    num = df.select_dtypes(include="number").iloc[:, :MAX_STATS_COLS]
    if num.empty:
        return "No numeric columns."
    rows = []
    for col in num.columns:
        s = num[col].dropna()
        rows.append(
            f"{col}: mean={s.mean():.2f}, min={s.min():.2f}, "
            f"max={s.max():.2f}, std={s.std():.2f}"
        )
    return "\n".join(rows)

def build_context(question: str, df: pd.DataFrame) -> str:
    schema  = ", ".join(f"{c}({t})" for c, t in df.dtypes.items())
    stats   = lean_stats(df)
    chunks  = vector_search(question)
    data_ctx = "\n".join(chunks) if chunks else df.head(5).fillna("").to_csv(index=False)
    return (
        f"Schema: {schema}\n\n"
        f"Stats:\n{stats}\n\n"
        f"Relevant data:\n{data_ctx}"
    )

SYSTEM = (
    "You are a concise data analyst. Answer in 3-5 sentences max unless code is needed. "
    "Use the provided schema, stats, and data rows to answer accurately. "
    "For ML/prediction questions provide short scikit-learn code."
)

# ── Streaming LLM generator ───────────────────────────────────────────────────

def stream_llm(system: str, user_msg: str) -> Generator[str, None, None]:
    """Yields SSE-formatted chunks as they arrive from Ollama."""
    stream = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user_msg},
        ],
        stream=True,
        options={
            "num_predict": 512,   # max tokens → faster cutoff
            "temperature": 0.2,   # lower = less 'thinking', more direct
            "top_p": 0.8,
        },
    )
    for chunk in stream:
        token = chunk["message"]["content"]
        if token:
            # SSE format: data: <token>\n\n
            yield f"data: {json.dumps({'token': token})}\n\n"
    yield "data: [DONE]\n\n"

# ── Background embedding ──────────────────────────────────────────────────────

def run_embedding(df: pd.DataFrame):
    global _embeddings, _chunks, _embed_status
    _embed_status.update({"state": "running", "progress": 0, "done": 0,
                           "total": len(df), "message": "Starting…"})
    t0 = time.time()
    all_vecs, all_texts = [], []
    try:
        for i in range(0, len(df), EMBED_BATCH):
            batch = df.iloc[i: i + EMBED_BATCH]
            texts = [row_to_text(r) for r in batch.fillna("").to_dict(orient="records")]
            vecs  = embed_texts_batch(texts)
            all_texts.extend(texts)
            all_vecs.append(vecs)
            done = min(i + EMBED_BATCH, len(df))
            _embed_status.update({
                "done": done,
                "progress": int(done / len(df) * 100),
                "message": f"Embedded {done}/{len(df)} rows…",
                "elapsed": round(time.time() - t0, 1),
            })
        _chunks     = all_texts
        _embeddings = np.vstack(all_vecs)
        _embed_status.update({
            "state": "done", "progress": 100,
            "message": f"✓ {len(_chunks)} rows embedded in {round(time.time()-t0,1)}s",
            "elapsed": round(time.time() - t0, 1),
        })
    except Exception as e:
        _embed_status.update({"state": "error", "message": str(e)})

# ── EDA helper ────────────────────────────────────────────────────────────────

def basic_eda(df: pd.DataFrame) -> dict:
    num_df = df.select_dtypes(include="number")
    cat_df = df.select_dtypes(exclude="number")

    def safe(v):
        if isinstance(v, np.integer):  return int(v)
        if isinstance(v, np.floating): return None if np.isnan(v) else float(v)
        return v

    summary = {
        "shape": list(df.shape), "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing": {c: int(df[c].isna().sum()) for c in df.columns},
        "numeric_stats": {}, "categorical_stats": {}, "correlations": {},
        "sample_rows": df.head(5).fillna("").astype(str).to_dict(orient="records"),
    }
    for col in num_df.columns:
        s = num_df[col].dropna()
        summary["numeric_stats"][col] = {
            "mean": safe(s.mean()), "median": safe(s.median()), "std": safe(s.std()),
            "min": safe(s.min()), "max": safe(s.max()),
            "q25": safe(s.quantile(0.25)), "q75": safe(s.quantile(0.75)), "skew": safe(s.skew()),
        }
    for col in cat_df.columns:
        vc = df[col].value_counts().head(10)
        summary["categorical_stats"][col] = {
            "unique": int(df[col].nunique()),
            "top_values": {str(k): int(v) for k, v in vc.items()},
        }
    if len(num_df.columns) > 1:
        corr = num_df.corr().round(3)
        summary["correlations"] = {
            c: {r: safe(corr.loc[r, c]) for r in corr.index} for c in corr.columns
        }
    return summary

# ══════════════════════════════════════════════════════════════════════════════
# Routes
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/")
def root():
    return {"status": "ok", "message": "MongoDB LLM Analyst API"}


@app.post("/connect")
def connect(req: ConnectRequest, background_tasks: BackgroundTasks):
    global _mongo_client, _db_name, _collection_name, _embeddings, _chunks
    try:
        client = MongoClient(req.uri, serverSelectionTimeoutMS=5000)
        client.admin.command("ping")
        _mongo_client, _db_name, _collection_name = client, req.db_name, req.collection_name
    except Exception as e:
        raise HTTPException(500, f"Connection failed: {e}")

    count = client[req.db_name][req.collection_name].estimated_document_count()
    _embeddings, _chunks = None, []

    embed_limit = min(count, MAX_EMBED_ROWS)
    docs = list(client[req.db_name][req.collection_name].find({}, {"_id": 0}).limit(embed_limit))
    df   = pd.DataFrame(docs)
    background_tasks.add_task(run_embedding, df)

    return {"status": "connected", "documents": count,
            "embedding": "started", "embed_rows": embed_limit}


@app.get("/embed/status")
def embed_status():
    return _embed_status


@app.get("/eda")
def eda():
    df = collection_to_df()
    if df.empty:
        raise HTTPException(404, "Collection is empty.")
    return basic_eda(df)


@app.get("/eda/narrative")
def eda_narrative():
    df      = collection_to_df()
    summary = basic_eda(df)
    # Slim down the summary before sending to LLM
    slim = {
        "shape": summary["shape"],
        "missing": summary["missing"],
        "numeric_stats": dict(list(summary["numeric_stats"].items())[:MAX_STATS_COLS]),
        "categorical_stats": dict(list(summary["categorical_stats"].items())[:3]),
    }
    system = (
        "You are a senior data analyst. Given an EDA summary JSON, write a concise "
        "narrative (max 200 words) covering data quality, distributions, and next steps."
    )
    resp = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": f"EDA:\n{json.dumps(slim, indent=2)}"},
        ],
        options={"num_predict": 400, "temperature": 0.2},
    )
    return {"eda": summary, "narrative": resp["message"]["content"]}


# ── ⚡ Streaming ask ──────────────────────────────────────────────────────────
@app.post("/ask/stream")
def ask_stream(req: QueryRequest):
    """Streams tokens back as Server-Sent Events."""
    df      = collection_to_df(limit=1000)
    context = build_context(req.question, df)
    user_msg = f"Context:\n{context}\n\nQuestion: {req.question}"

    return StreamingResponse(
        stream_llm(SYSTEM, user_msg),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ── Non-streaming ask (fallback) ──────────────────────────────────────────────
@app.post("/ask")
def ask(req: QueryRequest):
    df      = collection_to_df(limit=1000)
    context = build_context(req.question, df)
    resp    = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user",   "content": f"Context:\n{context}\n\nQuestion: {req.question}"},
        ],
        options={"num_predict": 512, "temperature": 0.2, "top_p": 0.8},
    )
    return {
        "question":    req.question,
        "answer":      resp["message"]["content"],
        "embed_state": _embed_status["state"],
    }


@app.post("/predict")
def predict(req: QueryRequest):
    df         = collection_to_df()
    schema_str = json.dumps({c: str(t) for c, t in df.dtypes.items()}, indent=2)
    sample_str = df.head(10).fillna("").to_csv(index=False)  # only 10 rows

    extra = ""
    if _embed_status["state"] == "done":
        relevant = vector_search(req.question, top_k=3)
        extra    = "\nRelevant rows:\n" + "\n".join(relevant)

    planning_prompt = (
        f"Schema:\n{schema_str}\n\nSample (10 rows):\n{sample_str}{extra}\n\n"
        f"Request: {req.question}\n\n"
        "Write complete, runnable scikit-learn Python code that:\n"
        "- Uses variable `df` (already a DataFrame)\n"
        "- Handles missing values and encodes categoricals\n"
        "- Trains a model and prints metrics\n"
        "- No matplotlib\n"
        "Put code in ```python block."
    )

    resp = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": "You are a concise ML engineer. Output only what is asked."},
            {"role": "user",   "content": planning_prompt},
        ],
        options={"num_predict": 800, "temperature": 0.1},
    )
    llm_response = resp["message"]["content"]

    code_match  = re.search(r"```python\s*(.*?)```", llm_response, re.DOTALL)
    exec_result = ""
    if code_match:
        code     = code_match.group(1)
        local_ns: dict[str, Any] = {"df": df.copy(), "pd": pd, "np": np}
        buf = io.StringIO(); sys.stdout = buf
        try:
            exec(code, local_ns)
        except Exception as e:
            exec_result = f"Execution error: {e}"
        finally:
            sys.stdout = sys.__stdout__
        exec_result = exec_result or buf.getvalue()

    return {"question": req.question, "llm_plan": llm_response, "exec_output": exec_result}


@app.get("/databases")
def list_databases():
    if _mongo_client is None:
        raise HTTPException(400, "Not connected.")
    return {db: _mongo_client[db].list_collection_names()
            for db in _mongo_client.list_database_names()}