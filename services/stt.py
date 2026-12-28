"""Speech to text: Whisper medium for French/English, a Darija LoRA for the rest."""
import os

import av
import torch
from dotenv import load_dotenv
from faster_whisper import WhisperModel, decode_audio

from services.device import on_device, pick_device
from services.lang_detect import pick_spoken_language, refine_language

load_dotenv()

DEVICE                    = pick_device("WHISPER_DEVICE")
COMPUTE_TYPE              = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
FAST_MODEL                = os.getenv("WHISPER_FAST_MODEL", "medium")
DARIJA_BASE               = "openai/whisper-large-v3-turbo"
DARIJA_ADAPTER            = "anaszil/whisper-large-v3-turbo-darija"
LANG_CONFIDENCE_THRESHOLD = float(os.getenv("LANG_CONFIDENCE_THRESHOLD", "0.85"))
SAMPLE_RATE               = 16_000

# Tunisian hint for transformers prompt_ids (short, high-frequency tokens)
TUNISIAN_WHISPER_HINT = (
    "عسلامة توّا باش مازال برشة علاش كيفاش "
    "وينو شنوّة متاعي متاعك عندي عندك أحنا"
)

_fast_model = None    # both models load on first use
_darija = None


class NoSpeechError(ValueError):
    """The recording is unreadable or contains no speech."""


def _load_fast():
    global _fast_model
    if _fast_model is None:
        print(f"[STT] Loading Whisper {FAST_MODEL} on {DEVICE}...")
        _fast_model = WhisperModel(FAST_MODEL, device=DEVICE, compute_type=COMPUTE_TYPE)
    return _fast_model


def _load_darija():
    global _darija
    if _darija is None:
        from peft import PeftModel
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        print("[STT] Loading the Darija model (first Arabic request)...")
        dtype = torch.float16 if DEVICE.startswith("cuda") else torch.float32
        base = WhisperForConditionalGeneration.from_pretrained(DARIJA_BASE, dtype=dtype)
        model = PeftModel.from_pretrained(base, DARIJA_ADAPTER).merge_and_unload()
        model = model.to(dtype).eval()
        processor = WhisperProcessor.from_pretrained(DARIJA_BASE)
        _darija = (model, processor)
    return _darija


def _transcribe_darija(audio) -> str:
    model, processor = _load_darija()
    # Whisper reads 30-second windows; 28 leaves a margin.
    window = 28 * SAMPLE_RATE
    parts = []
    with on_device(model, DEVICE), torch.inference_mode():
        prompt_ids = processor.get_prompt_ids(TUNISIAN_WHISPER_HINT, return_tensors="pt").to(DEVICE)
        for start in range(0, len(audio), window):
            piece = audio[start:start + window]
            if len(piece) < SAMPLE_RATE // 5:
                continue
            features = processor(
                piece, sampling_rate=SAMPLE_RATE, return_tensors="pt"
            ).input_features.to(DEVICE, model.dtype)
            ids = model.generate(
                features, language="arabic", task="transcribe",
                prompt_ids=prompt_ids, max_new_tokens=200,
            )
            text = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
            # Some transformers versions return the hint in front of the text.
            parts.append(text.removeprefix(TUNISIAN_WHISPER_HINT).strip())
    return " ".join(p for p in parts if p)


def stt(file_path: str) -> dict:
    """
    Transcribe an audio file in any format FFmpeg can read.

    Returns {"text", "language", "confidence", "model_used"}, where language is
    one of "fr", "en", "ar-darija" or "mixed".
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Audio file not found: {file_path}")
    try:
        audio = decode_audio(file_path, sampling_rate=SAMPLE_RATE)
    except (av.error.FFmpegError, IndexError) as exc:  # IndexError: no audio track
        raise NoSpeechError("This file could not be read as audio.") from exc

    fast = _load_fast()
    # Drop silence first: Whisper invents sentences when there is no speech.
    from faster_whisper.vad import get_speech_timestamps
    speech = get_speech_timestamps(audio)
    if not speech:
        raise NoSpeechError("No speech was found in the recording.")
    audio = audio[speech[0]["start"]:speech[-1]["end"]]

    _, _, all_probs = fast.detect_language(audio)
    lang, confidence = pick_spoken_language(dict(all_probs), LANG_CONFIDENCE_THRESHOLD)
    print(f"[STT] Detected '{lang}' ({confidence:.0%})")

    if lang in ("fr", "en"):
        segments, _ = fast.transcribe(audio, beam_size=5, language=lang)
        text = " ".join(s.text.strip() for s in segments).strip()
        model_used = f"whisper-{FAST_MODEL}"
    else:
        text = _transcribe_darija(audio)
        model_used = "whisper-darija-lora"

    if not text:
        raise NoSpeechError("No speech was found in the recording.")
    return {
        "text": text,
        "language": refine_language(lang, text),
        "confidence": round(confidence, 3),
        "model_used": model_used,
    }


if __name__ == "__main__":  # python -m services.stt clip.wav
    import sys
    print(stt(sys.argv[1]))
