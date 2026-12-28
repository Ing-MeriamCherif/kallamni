"""Decodes real files, which catches incompatible audio library versions."""
import wave

import pytest

pytest.importorskip("faster_whisper")

from services.stt import NoSpeechError, stt


def test_silence_is_decoded_and_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr("services.stt._load_fast", lambda: None)
    path = tmp_path / "silence.wav"
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(b"\0" * 64000)
    with pytest.raises(NoSpeechError, match="No speech"):
        stt(str(path))


def test_file_that_is_not_audio(tmp_path):
    path = tmp_path / "bad.webm"
    path.write_text("not audio")
    with pytest.raises(NoSpeechError, match="could not be read"):
        stt(str(path))
