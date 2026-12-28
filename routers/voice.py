"""HTTP endpoints. They are plain functions so slow model work runs in threads."""
import os
import re
import tempfile
import threading
import time
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from services import sessions
from services.lang_detect import detect_text_language

router = APIRouter(prefix="/api")

MAX_UPLOAD_BYTES  = int(os.getenv("MAX_UPLOAD_MB", "15")) * 1024 * 1024
AUDIO_TTL_SECONDS = int(os.getenv("AUDIO_TTL_SECONDS", "3600"))

# One request uses the models at a time: they share one GPU.
_pipeline = threading.Lock()


class ChatRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    session_id: str | None = None
    speak: bool = True


class Reply(BaseModel):
    session_id: str
    transcript: str
    language: str
    reply: str
    audio_url: str | None
    warning: str | None = None
    timings: dict[str, float]


# The model libraries take seconds to import, so load them on first use.
def run_stt(path: str) -> dict:
    from services.stt import stt
    return stt(path)


def run_llm(text: str, language: str, history: list[dict]) -> str:
    from services.llm import llm
    return llm(text, language, history)


def run_tts(text: str, language: str) -> str:
    from services.tts import tts
    return tts(text, language)


def _audio_dir() -> Path:
    return Path(os.getenv("TEMP_AUDIO_DIR", "temp_audio"))


def _delete_old_audio() -> None:
    limit = time.time() - AUDIO_TTL_SECONDS
    for pattern in ("*.wav", "*.mp3"):
        for path in _audio_dir().glob(pattern):
            if path.stat().st_mtime < limit:
                path.unlink(missing_ok=True)


def _answer(text: str, language: str, session_id: str | None, speak: bool, timings: dict) -> Reply:
    session_id, history = sessions.open_session(session_id)
    start = time.perf_counter()
    try:
        reply = run_llm(text, language, history)
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    timings["llm"] = round(time.perf_counter() - start, 2)
    sessions.add_turn(session_id, text, reply)

    audio_url = warning = None
    if speak:
        start = time.perf_counter()
        try:
            audio_url = f"/api/audio/{Path(run_tts(reply, language)).name}"
        except Exception as exc:  # a text reply is still useful without a voice
            print(f"[API] No audio: {type(exc).__name__}: {exc}")
            warning = "The reply could not be spoken. See the server log."
        timings["tts"] = round(time.perf_counter() - start, 2)
    return Reply(session_id=session_id, transcript=text, language=language,
                 reply=reply, audio_url=audio_url, warning=warning, timings=timings)


@router.post("/voice", response_model=Reply)
def voice(audio: UploadFile = File(...), session_id: str | None = Form(None)):
    """Take a recording and return its transcript, a reply and the spoken reply."""
    data = audio.file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(400, "The recording is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "The recording is too large.")

    _delete_old_audio()
    timings: dict[str, float] = {}
    with tempfile.NamedTemporaryFile(suffix=".audio") as f, _pipeline:
        f.write(data)
        f.flush()
        start = time.perf_counter()
        try:
            heard = run_stt(f.name)
        except ValueError as exc:  # includes NoSpeechError
            raise HTTPException(422, str(exc)) from exc
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            print(f"[API] {exc}")
            raise HTTPException(503, "The GPU is out of memory. Close other programs that use it, "
                                     "then try again.") from exc
        timings["stt"] = round(time.perf_counter() - start, 2)
        return _answer(heard["text"], heard["language"], session_id, True, timings)


@router.post("/chat", response_model=Reply)
def chat(body: ChatRequest):
    """Take typed text and return a reply, spoken unless speak is false."""
    text = body.text.strip()
    if not text:
        raise HTTPException(422, "The message is empty.")
    _delete_old_audio()
    with _pipeline:
        return _answer(text, detect_text_language(text), body.session_id, body.speak, {})


@router.get("/audio/{name}")
def get_audio(name: str):
    if not re.fullmatch(r"[0-9a-f-]{36}\.(wav|mp3)", name):
        raise HTTPException(404, "Audio not found.")
    path = _audio_dir() / name
    if not path.is_file():
        raise HTTPException(404, "Audio not found.")
    return FileResponse(path, media_type="audio/wav" if name.endswith("wav") else "audio/mpeg")


@router.delete("/sessions/{session_id}", status_code=204)
def forget(session_id: str):
    if not sessions.delete_session(session_id):
        raise HTTPException(404, "Conversation not found.")
