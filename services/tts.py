import asyncio
import os
import uuid
from pathlib import Path

import torch

# ── Config ───────────────────────────────────────────────────────────────────
TEMP_DIR      = os.getenv("TEMP_AUDIO_DIR", "temp_audio")
MODELS_DIR    = os.getenv("TTS_MODELS_DIR", "models/darija_tts")

# XTTS Darija model files
CONFIG_URL       = "https://huggingface.co/medmac01/darija_xtt_2.0/resolve/main/config.json"
VOCAB_URL        = "https://huggingface.co/medmac01/darija_xtt_2.0/resolve/main/vocab.json"
MODEL_URL        = "https://huggingface.co/medmac01/darija_xtt_2.0/resolve/main/model_2.1.pth"
SPEAKER_REF_URL  = "https://huggingface.co/medmac01/darija_xtt_2.0/resolve/main/speaker_ref.wav"

# Edge-TTS voices (FR + EN only)
EDGE_VOICE_MAP: dict[str, str] = {
    "en": "en-US-JennyNeural",
    "fr": "fr-FR-DeniseNeural",
}

# gTTS fallback (FR + EN only)
GTTS_LANG_MAP: dict[str, str] = {
    "en": "en",
    "fr": "fr",
}

# Languages routed to Darija XTTS
DARIJA_LANGS = {"ar", "ar-darija", "mixed"}

# ── Lazy-loaded XTTS model ───────────────────────────────────────────────────
_xtts_model        = None
_speaker_ref_path  = None


def _get_xtts_model():
    """Download model files on first call, then cache in memory."""
    global _xtts_model, _speaker_ref_path

    if _xtts_model is not None:
        return _xtts_model, _speaker_ref_path

    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    base = Path(MODELS_DIR)
    base.mkdir(parents=True, exist_ok=True)

    config_path      = base / "config.json"
    vocab_path       = base / "vocab.json"
    model_path       = base / "model.pth"
    _speaker_ref_path = str(base / "speaker_ref.wav")

    # Download missing files
    files = [
        (CONFIG_URL,      config_path),
        (VOCAB_URL,       vocab_path),
        (MODEL_URL,       model_path),
        (SPEAKER_REF_URL, Path(_speaker_ref_path)),
    ]
    for url, path in files:
        if not path.exists():
            print(f"[TTS-Darija] Downloading {path.name} ...")
            torch.hub.download_url_to_file(url, str(path))

    print("[TTS-Darija] Loading XTTS model...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[TTS-Darija] Device: {device}")

    config = XttsConfig()
    config.load_json(str(config_path))

    model = Xtts.init_from_config(config)
    model.load_checkpoint(
        config,
        checkpoint_path=str(model_path),
        vocab_path=str(vocab_path),
        use_deepspeed=False,
        eval=True,
    )
    model.to(device)

    _xtts_model = model
    print("[TTS-Darija] XTTS model ready.")
    return _xtts_model, _speaker_ref_path


# ── Darija TTS (XTTS local) ──────────────────────────────────────────────────

def _tts_darija(text: str, out_path: str, speaker_wav: str = None) -> None:
    import numpy as np
    import scipy.io.wavfile as wav_writer

    model, default_speaker = _get_xtts_model()
    speaker = speaker_wav or default_speaker

    print(f"[TTS-Darija] Synthesising with XTTS | speaker_ref={Path(speaker).name}")
    gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(
        audio_path=[speaker]
    )
    out = model.inference(
        text,
        "ar",                        # language code XTTS expects
        gpt_cond_latent,
        speaker_embedding,
        temperature=0.65,
    )

    # XTTS returns raw WAV numpy array at 24kHz — save as .wav then rename
    wav_path = out_path.replace(".mp3", ".wav")
    wav_writer.write(wav_path, 24000, np.array(out["wav"]))

    # Convert WAV → MP3 with ffmpeg (already on most systems)
    ret = os.system(f'ffmpeg -y -i "{wav_path}" -q:a 2 "{out_path}" -loglevel quiet')
    if ret != 0 or not os.path.exists(out_path):
        # ffmpeg missing — just keep the .wav and rename
        os.rename(wav_path, out_path.replace(".mp3", ".wav"))
        out_path_actual = out_path.replace(".mp3", ".wav")
        print(f"[TTS-Darija] ffmpeg not found — saved as WAV: {out_path_actual}")
        return
    os.remove(wav_path)


# ── Edge-TTS (FR + EN primary) ───────────────────────────────────────────────

async def _synthesise_edge(text: str, voice: str, out_path: str) -> None:
    import edge_tts
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(out_path)


def _tts_edge(text: str, language: str, out_path: str) -> None:
    voice = EDGE_VOICE_MAP[language]
    print(f"[TTS] Edge-TTS: language='{language}' → voice='{voice}'")
    asyncio.run(_synthesise_edge(text, voice, out_path))


# ── gTTS (FR + EN fallback) ──────────────────────────────────────────────────

def _tts_gtts(text: str, language: str, out_path: str) -> None:
    from gtts import gTTS
    lang = GTTS_LANG_MAP[language]
    print(f"[TTS] gTTS fallback: language='{language}' → lang='{lang}'")
    gTTS(text=text, lang=lang, slow=False).save(out_path)


# ── Helpers ──────────────────────────────────────────────────────────────────

def _verify(path: str, engine: str) -> str:
    """Accept .wav too if ffmpeg wasn't available."""
    wav_alt = path.replace(".mp3", ".wav")
    actual  = path if os.path.exists(path) else wav_alt
    if not os.path.exists(actual) or os.path.getsize(actual) == 0:
        raise RuntimeError(f"{engine} produced an empty / missing file: {path}")
    print(f"[TTS] ✓ {engine} done — {os.path.getsize(actual):,} bytes → {actual}")
    return actual


# ── Public API ───────────────────────────────────────────────────────────────

def tts(text: str, language: str, speaker_wav: str = None) -> str:
    """
    Convert *text* to speech and return the path to a generated audio file.

    Routing:
      ar / ar-darija / mixed  →  XTTS Darija (local, free, GPU)
      fr / en                 →  Edge-TTS neural, falls back to gTTS

    Parameters
    ----------
    text        : Reply text to synthesise.
    language    : Language code from stt() — "fr", "en", "ar-darija", "mixed"
    speaker_wav : Optional path to a .wav file to clone the voice (Darija only).
                  If None, uses the default speaker_ref.wav from the model repo.

    Returns
    -------
    str : Path to the generated audio file (MP3 or WAV) inside temp_audio/.
    """
    if not text or not text.strip():
        raise ValueError("tts() received empty text — nothing to synthesise.")

    os.makedirs(TEMP_DIR, exist_ok=True)
    out_path = os.path.join(TEMP_DIR, f"{uuid.uuid4()}.mp3")
    print(f"[TTS] {len(text)} chars | language='{language}' → {out_path}")

    # ── Darija / Arabic → XTTS local ─────────────────────────────────────────
    if language in DARIJA_LANGS:
        _tts_darija(text, out_path, speaker_wav)
        return _verify(out_path, "XTTS-Darija")

    # ── FR / EN → Edge-TTS with gTTS fallback ────────────────────────────────
    try:
        _tts_edge(text, language, out_path)
        return _verify(out_path, "Edge-TTS")
    except Exception as edge_err:
        print(f"[TTS] Edge-TTS failed ({type(edge_err).__name__}: {edge_err})")
        print("[TTS] Falling back to gTTS...")
        if os.path.exists(out_path):
            os.remove(out_path)

    _tts_gtts(text, language, out_path)
    return _verify(out_path, "gTTS")


# ── Smoke test: python services/tts.py ───────────────────────────────────────

if __name__ == "__main__":
    samples = [
        ("Bonjour, comment puis-je vous aider aujourd'hui ?", "fr"),
        ("Hello! How can I assist you today?", "en"),
        ("فاش ممكن نعاونك في حاجة؟", "ar-darija"),
    ]
    for sample_text, sample_lang in samples:
        path = tts(sample_text, sample_lang)
        print(f"  → [{sample_lang}] saved to {path}\n")