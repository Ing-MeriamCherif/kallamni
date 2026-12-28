import pytest

from services import tts as module
from services.tts import clean_text, split_text


def test_clean_text_removes_markdown_and_emojis():
    assert clean_text("**Bonjour** 😊\n- ça va") == "Bonjour - ça va"


def test_split_text_separates_scripts():
    pieces = split_text("نحب نعمل réclamation على الكولي")
    assert [lang for _, lang in pieces] == ["ar", "fr", "ar"]


def test_split_text_respects_limit_and_keeps_every_word():
    text = "كلمة " * 200
    pieces = split_text(text)
    assert all(len(p) <= module.XTTS_MAX for p, _ in pieces)
    assert " ".join(p for p, _ in pieces).split() == text.split()


def fail(*_):
    raise RuntimeError("broken")


def write(_text, _lang, path):
    with open(path, "wb") as f:
        f.write(b"audio")


def test_cloud_voices_are_off_by_default(monkeypatch, tmp_path):
    monkeypatch.setattr(module, "TEMP_DIR", str(tmp_path))
    monkeypatch.setattr(module, "ALLOW_CLOUD", False)
    monkeypatch.setattr(module, "_tts_piper", fail)
    monkeypatch.setattr(module, "_tts_edge", write)
    with pytest.raises(RuntimeError, match="broken"):
        module.tts("Bonjour", "fr")


def test_cloud_fallback_when_enabled(monkeypatch, tmp_path):
    monkeypatch.setattr(module, "TEMP_DIR", str(tmp_path))
    monkeypatch.setattr(module, "ALLOW_CLOUD", True)
    monkeypatch.setattr(module, "_tts_piper", fail)
    monkeypatch.setattr(module, "_tts_edge", write)
    assert module.tts("Bonjour", "fr").endswith(".mp3")


def test_unknown_language_does_not_crash(monkeypatch, tmp_path):
    monkeypatch.setattr(module, "TEMP_DIR", str(tmp_path))
    monkeypatch.setattr(module, "_tts_piper", write)
    assert module.tts("Hola", "es").endswith(".wav")
