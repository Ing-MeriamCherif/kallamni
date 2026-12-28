"""API tests with the models replaced by fakes, so they need no GPU or Ollama."""
import uuid

import pytest
from fastapi.testclient import TestClient

from main import app
from routers import voice
from services import sessions


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("TEMP_AUDIO_DIR", str(tmp_path))
    seen = []

    def fake_llm(text, language, history):
        seen.append((text, language, history))
        return f"reply {len(seen)}"

    def fake_tts(text, language):
        path = tmp_path / f"{uuid.uuid4()}.wav"
        path.write_bytes(b"RIFF")
        return str(path)

    monkeypatch.setattr(voice, "run_stt", lambda path: {"text": "Bonjour", "language": "fr"})
    monkeypatch.setattr(voice, "run_llm", fake_llm)
    monkeypatch.setattr(voice, "run_tts", fake_tts)
    test_client = TestClient(app)
    test_client.seen = seen
    return test_client


def test_voice_returns_playable_audio(client):
    data = client.post("/api/voice", files={"audio": ("a.webm", b"123")}).json()
    assert (data["transcript"], data["language"], data["reply"]) == ("Bonjour", "fr", "reply 1")
    audio = client.get(data["audio_url"])
    assert audio.status_code == 200 and audio.headers["content-type"] == "audio/wav"


def test_history_is_passed_on_then_forgotten(client):
    first = client.post("/api/chat", json={"text": "Bonjour"}).json()
    sid = first["session_id"]
    client.post("/api/chat", json={"text": "Merci", "session_id": sid})
    assert client.seen[1][2] == [{"role": "user", "content": "Bonjour"},
                                 {"role": "assistant", "content": "reply 1"}]
    assert client.delete(f"/api/sessions/{sid}").status_code == 204
    assert client.delete(f"/api/sessions/{sid}").status_code == 404


def test_history_is_limited(client):
    sid = None
    for _ in range(sessions.MAX_MESSAGES + 3):
        sid = client.post("/api/chat", json={"text": "Bonjour", "session_id": sid}).json()["session_id"]
    assert len(client.seen[-1][2]) == sessions.MAX_MESSAGES


def test_reply_survives_a_broken_voice(client, monkeypatch):
    def broken(*_):
        raise RuntimeError("no voice")
    monkeypatch.setattr(voice, "run_tts", broken)
    data = client.post("/api/chat", json={"text": "Bonjour"}).json()
    assert data["reply"] and data["audio_url"] is None and data["warning"]


def test_ollama_down_is_a_clear_503(client, monkeypatch):
    def down(*_):
        raise RuntimeError("Could not connect to Ollama")
    monkeypatch.setattr(voice, "run_llm", down)
    response = client.post("/api/chat", json={"text": "Bonjour"})
    assert response.status_code == 503 and "Ollama" in response.json()["detail"]


def test_full_gpu_is_a_clear_503(client, monkeypatch):
    def full(*_):
        raise RuntimeError("CUDA failed with error out of memory")
    monkeypatch.setattr(voice, "run_stt", full)
    response = client.post("/api/voice", files={"audio": ("a.webm", b"123")})
    assert response.status_code == 503 and "GPU" in response.json()["detail"]


def test_bad_input(client, monkeypatch):
    assert client.post("/api/voice", files={"audio": ("a.webm", b"")}).status_code == 400
    assert client.post("/api/chat", json={"text": "   "}).status_code == 422
    monkeypatch.setattr(voice, "MAX_UPLOAD_BYTES", 2)
    assert client.post("/api/voice", files={"audio": ("a.webm", b"123")}).status_code == 413


def test_audio_endpoint_only_serves_generated_files(client):
    assert client.get("/api/audio/..%2Fmain.py").status_code == 404
    assert client.get("/api/audio/main.py").status_code == 404


def test_page_loads(client):
    assert "Kallamni" in client.get("/").text
