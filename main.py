"""Kallamni: a voice assistant for Tunisian Darija, French and English."""
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()  # before the imports below read their settings

from fastapi import FastAPI
from fastapi.responses import FileResponse

from routers.voice import router
from services.llm import OLLAMA_HOST, OLLAMA_MODEL

app = FastAPI(title="Kallamni", version="1.0.0")
app.include_router(router)

INDEX = Path(__file__).parent / "static" / "index.html"


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(INDEX)


@app.get("/health")
def health():
    """Report whether Ollama is running and has the chosen model."""
    try:
        tags = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=3).json()
        names = {m["name"] for m in tags.get("models", [])}
        ready = OLLAMA_MODEL in names or f"{OLLAMA_MODEL}:latest" in names
        ollama = "ok" if ready else f"model missing, run: ollama pull {OLLAMA_MODEL}"
    except (requests.RequestException, ValueError):
        ollama = "not reachable"
    return {"status": "ok" if ollama == "ok" else "degraded", "ollama": ollama, "model": OLLAMA_MODEL}
