"""Text to speech: XTTS for Darija, Piper for French and English. Both run locally."""
import asyncio
import os
import re
import uuid
import wave
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

load_dotenv()

# ── Config ───────────────────────────────────────────────────────────────────
TEMP_DIR    = os.getenv("TEMP_AUDIO_DIR", "temp_audio")
MODELS_DIR  = os.getenv("TTS_MODELS_DIR", "models/darija_tts")
# Off by default: the cloud voices send the reply text to Microsoft or Google.
ALLOW_CLOUD = os.getenv("TTS_ALLOW_CLOUD", "false").lower() in ("1", "true", "yes")

XTTS_REPO   = "medmac01/darija_xtt_2.0"
XTTS_RATE   = 24_000
XTTS_MAX    = 150   # XTTS cuts off Arabic text longer than 166 characters

PIPER_REPO = "rhasspy/piper-voices"
PIPER_VOICES = {
    "fr": "fr/fr_FR/siwis/medium/fr_FR-siwis-medium.onnx",
    "en": "en/en_US/lessac/medium/en_US-lessac-medium.onnx",
}
EDGE_VOICES = {"en": "en-US-JennyNeural", "fr": "fr-FR-DeniseNeural"}

DARIJA_LANGS = {"ar", "ar-darija", "mixed"}

_xtts = None
_piper = {}


# ── Text preparation ─────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Remove markdown and emojis, which voices read out or stumble on."""
    text = re.sub(r"[*_`#>|~]+", " ", text)
    text = re.sub(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def split_text(text: str, limit: int = XTTS_MAX) -> list[tuple[str, str]]:
    """Split a reply into short (text, "ar" or "fr") pieces, by script and sentence."""
    pieces = []
    runs = re.findall(r"[^\u0600-\u06FF]*[\u0600-\u06FF][^a-zA-ZÀ-ÿ]*|[^\u0600-\u06FF]+", text)
    for run in runs:
        # A run can start with Latin words before its first Arabic letter.
        first_arabic = re.search(r"[\u0600-\u06FF]", run)
        first_latin = re.search(r"[a-zA-ZÀ-ÿ]", run)
        if first_arabic and first_latin and first_latin.start() < first_arabic.start():
            parts = [(run[:first_arabic.start()], "fr"), (run[first_arabic.start():], "ar")]
        else:
            parts = [(run, "ar" if first_arabic else "fr")]
        for part, lang in parts:
            for sentence in re.split(r"(?<=[.!?؟،;:])\s+", part):
                line = ""
                for word in sentence.split():
                    if line and len(line) + 1 + len(word) > limit:
                        pieces.append((line, lang))
                        line = ""
                    line = f"{line} {word}".strip()
                if re.search(r"\w", line):
                    pieces.append((line, lang))
    return pieces


def _write_wav(path: str, samples: np.ndarray, rate: int) -> None:
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(pcm.tobytes())


# ── Darija (XTTS) ────────────────────────────────────────────────────────────

def _load_xtts():
    """Download the model on first use, then keep it in memory."""
    global _xtts
    if _xtts is not None:
        return _xtts

    import torch
    from huggingface_hub import hf_hub_download
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    config_path, vocab_path, speaker = (
        hf_hub_download(XTTS_REPO, name)
        for name in ("config.json", "vocab.json", "speaker_ref.wav")
    )
    # The published 5.6 GB checkpoint includes training state. Keep only the weights.
    slim = Path(MODELS_DIR) / "xtts_weights.pth"
    if not slim.exists():
        print("[TTS] Preparing the Darija voice (first run only)...")
        full = torch.load(hf_hub_download(XTTS_REPO, "model_2.1.pth"),
                          map_location="cpu", mmap=True, weights_only=False)
        slim.parent.mkdir(parents=True, exist_ok=True)
        partial = slim.with_suffix(".partial")
        torch.save({"model": full["model"]}, partial)
        del full
        partial.rename(slim)

    config = XttsConfig()
    config.load_json(config_path)
    model = Xtts.init_from_config(config)
    model.load_checkpoint(config, checkpoint_path=str(slim), vocab_path=vocab_path,
                          use_deepspeed=False, eval=True)
    _xtts = (model, speaker)
    return _xtts


def _tts_darija(text: str, out_path: str, speaker_wav: str | None = None) -> None:
    import torch
    from services.device import on_device, pick_device

    model, default_speaker = _load_xtts()
    pause = np.zeros(int(XTTS_RATE * 0.12), dtype=np.float32)
    audio = []
    with on_device(model, pick_device("TTS_DEVICE")), torch.inference_mode():
        latent, embedding = model.get_conditioning_latents(audio_path=[speaker_wav or default_speaker])
        for piece, lang in split_text(text):
            out = model.inference(piece, lang, latent, embedding, temperature=0.65)
            audio += [np.asarray(out["wav"], dtype=np.float32), pause]
    if not audio:
        raise RuntimeError("There was nothing to say in the reply.")
    _write_wav(out_path, np.concatenate(audio), XTTS_RATE)


# ── French and English ───────────────────────────────────────────────────────

def _tts_piper(text: str, language: str, out_path: str) -> None:
    from huggingface_hub import hf_hub_download
    from piper import PiperVoice

    if language not in _piper:
        name = PIPER_VOICES[language]
        config = hf_hub_download(PIPER_REPO, name + ".json")
        _piper[language] = PiperVoice.load(hf_hub_download(PIPER_REPO, name), config_path=config)
    with wave.open(out_path, "wb") as f:
        _piper[language].synthesize_wav(text, f)


def _tts_edge(text: str, language: str, out_path: str) -> None:
    import edge_tts
    asyncio.run(edge_tts.Communicate(text, EDGE_VOICES[language]).save(out_path))


def _tts_gtts(text: str, language: str, out_path: str) -> None:
    from gtts import gTTS
    gTTS(text=text, lang=language).save(out_path)


# ── Public API ───────────────────────────────────────────────────────────────

def tts(text: str, language: str, speaker_wav: str | None = None) -> str:
    """
    Turn text into speech and return the path of the audio file.

    language is a code from stt(). Darija and mixed text use XTTS, and speaker_wav
    can point to a recording whose voice it should copy. French and English use
    Piper, with cloud voices as a fallback only if TTS_ALLOW_CLOUD is on.
    """
    text = clean_text(text or "")
    if not text:
        raise ValueError("tts() received empty text.")

    os.makedirs(TEMP_DIR, exist_ok=True)
    base = os.path.join(TEMP_DIR, str(uuid.uuid4()))

    # Darija voices are also used if the reply came back in Arabic script anyway.
    if language in DARIJA_LANGS or re.search(r"[\u0600-\u06FF]", text):
        attempts = [("XTTS", ".wav", lambda p: _tts_darija(text, p, speaker_wav))]
    else:
        lang = language if language in PIPER_VOICES else "fr"
        attempts = [("Piper", ".wav", lambda p: _tts_piper(text, lang, p))]
        if ALLOW_CLOUD:
            attempts += [("Edge-TTS", ".mp3", lambda p: _tts_edge(text, lang, p)),
                         ("gTTS", ".mp3", lambda p: _tts_gtts(text, lang, p))]

    error = None
    for engine, suffix, speak in attempts:
        path = base + suffix
        try:
            speak(path)
            if os.path.getsize(path) == 0:
                raise RuntimeError("empty audio file")
            print(f"[TTS] {engine}: {path}")
            return path
        except Exception as exc:
            print(f"[TTS] {engine} failed: {type(exc).__name__}: {exc}")
            Path(path).unlink(missing_ok=True)
            error = exc
    raise RuntimeError(f"Speech synthesis failed: {error}") from error


if __name__ == "__main__":  # python -m services.tts
    for sample, code in [
        ("Bonjour, comment puis-je vous aider aujourd'hui ?", "fr"),
        ("Hello! How can I assist you today?", "en"),
        ("عسلامة، كيفاش نجم نعاونك؟", "ar-darija"),
    ]:
        print(code, tts(sample, code))
