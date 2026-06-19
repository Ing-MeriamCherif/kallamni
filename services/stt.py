import os
import torch
from dotenv import load_dotenv
from faster_whisper import WhisperModel
import re
load_dotenv()

DEVICE                    = os.getenv("WHISPER_DEVICE", "cuda")
COMPUTE_TYPE              = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
EXPECTED_LANGS            = {"ar", "fr"}
LANG_CONFIDENCE_THRESHOLD = 0.85

# ── Tunisian Darija Bilingual Lexicon ──────────────────────────────────────
TUNISIAN_PROMPT_ARABIC = {
    "greetings": {
        "aslema": "عسلامة",
        "ahla": "أهْلا",
        "sabah_el_khir": "صباح الخير",
        "msa_el_khir": "مساء الخير"
    },
    "verbs": {
        "nheb": "نحبّ",
        "nrajew": "نرجاو",
        "nrou7": "نروّح",
        "njib": "نجيب",
        "nchouf": "نشوف",
        "naamel": "نعمل",
        "nkallm": "نكلّم"
    },
    "common_words": {
        "tawa": "توّا",
        "bch": "باش",
        "mrigel": "مريڤل",
        "yezzi": "يزّي",
        "barcha": "برشة",
        "mazel": "مازال",
        "belhak": "بالحقّ"
    },
    "questions": {
        "chnowa": "شنوّة",
        "chnia": "شنيّة",
        "3lech": "علاش",
        "kifech": "كيفاش",
        "winou": "وينو",
        "emnin": "منين",
        "wa9tech": "وقتّاش"
    },
    "pronouns_connectors": {
        "ena": "أنا",
        "enti": "أنتِ",
        "huwa": "هوّا",
        "hia": "هيّا",
        "a7na": "أحنا",
        "3aandi": "عندي",
        "3andek": "عندك",
        "mte3i": "متاعي",
        "mte3ek": "متاعك"
    },
    "numbers": {
        "wa7ed": "واحد",
        "zouz": "زوز",
        "tletha": "تلاثة",
        "arb3a": "أربعة",
        "5amsa": "خمسة"
    },
    "french_mixing": {
        "service": "سيرفيس",
        "dossier": "دوسي",
        "demande": "دومند",
        "problème": "بروبلام",
        "besoin": "بوزوان"
    }
}

# Tunisian hint for transformers prompt_ids (short, high-frequency tokens)
TUNISIAN_WHISPER_HINT = (
    "عسلامة توّا باش مازال برشة علاش كيفاش "
    "وينو شنوّة متاعي متاعك عندي عندك أحنا"
)
def _refine_language(lang: str, confidence: float, text: str) -> str:
    """
    Catches the one case Whisper gets wrong:
    mixed Darija+French being labelled as pure French.
    """
    if lang == "en" and confidence >= 0.90:
        return "en"

    arabic_chars = len(re.findall(r'[\u0600-\u06FF]', text))
    latin_chars  = len(re.findall(r'[a-zA-Z]', text))
    words        = text.lower().split()
    french_hits  = sum(1 for w in words if w in {"je","tu","il","pas","avec","pour","dans","que","qui"})
    french_ratio = french_hits / max(len(words), 1)

    if arabic_chars > latin_chars:
        return "ar-darija"

    if lang == "fr" and french_ratio < 0.15:
        return "mixed"   # French label but not enough French words → mixed

    return lang

def _build_whisper_prompt(lexicon: dict) -> str:
    """Flatten bilingual lexicon to Arabic script string."""
    arabic_tokens = []
    for category, entries in lexicon.items():
        for arabizi, arabic in entries.items():
            arabic_tokens.append(arabic)
    return "، ".join(arabic_tokens)

TUNISIAN_PROMPT = _build_whisper_prompt(TUNISIAN_PROMPT_ARABIC)

# ── Fast model (language detection + EN/FR transcription) ──────────────────
print("Loading Whisper base for language detection...")
fast_model = WhisperModel("base", device=DEVICE, compute_type=COMPUTE_TYPE)
print("Fast model ready.")

darija_pipeline = None  # lazy loaded on first Arabic request


def _load_darija():
    global darija_pipeline
    if darija_pipeline is not None:
        return

    from peft import PeftModel
    from transformers import (
        WhisperForConditionalGeneration,
        WhisperProcessor,
        pipeline,
    )

    print("Loading Darija LoRA model (first Arabic request)...")
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    base = WhisperForConditionalGeneration.from_pretrained(
        "openai/whisper-large-v3-turbo",
        torch_dtype=dtype,
        device_map="cuda"
    )
    model = PeftModel.from_pretrained(base, "anaszil/whisper-large-v3-turbo-darija")
    model = model.to("cuda")
    model = model.half()

    processor = WhisperProcessor.from_pretrained(
        "openai/whisper-large-v3-turbo", language="Arabic", task="transcribe"
    )

    # Tokenize Tunisian hint for decoder priming
    prompt_ids = processor.get_prompt_ids(
        TUNISIAN_WHISPER_HINT,
        return_tensors="pt"
    ).to("cuda")

    darija_pipeline = pipeline(
        task="automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        chunk_length_s=15,
        batch_size=8,
        device=0,
        return_timestamps=True,
        generate_kwargs={
            "language": "arabic",
            "task": "transcribe",
            "prompt_ids": prompt_ids,
        }
    )

    print(f"Darija model device: {next(model.parameters()).device}")
    print(f"Darija model dtype:  {next(model.parameters()).dtype}")
    print("Darija model ready.")


def _detect_language(file_path: str) -> tuple[str, float]:
    """Run only language detection — no full transcription."""
    _, info = fast_model.transcribe(file_path, beam_size=1, language=None)
    return info.language, info.language_probability


def stt(file_path: str) -> dict:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    # Step 1 — fast language detection
    lang, confidence = _detect_language(file_path)

    print(f"[STT] Detected language: '{lang}' (confidence: {confidence:.0%})")

    # Step 2 — route to the right model
    use_fast = lang in {"en", "fr"} and confidence >= LANG_CONFIDENCE_THRESHOLD

    if use_fast:
        print("[STT] Routing to fast Whisper base...")
        segments, info  = fast_model.transcribe(file_path, beam_size=5)
        segments_list   = list(segments)
        text            = " ".join([s.text for s in segments_list]).strip()
        refined_lang = _refine_language(lang, confidence, text)

        return {
            "text": text,
            "language": refined_lang,
            "confidence": round(info.language_probability, 3),
            "segments": [
                {"start": s.start, "end": s.end, "text": s.text.strip()}
                for s in segments_list
            ],
            "model_used": "whisper-base"
        }

    else:
        print("[STT] Routing to Darija LoRA model...")
        _load_darija()
        output = darija_pipeline(file_path)
        chunks = output.get("chunks", [])
    
        return {
            "text": output["text"].strip(),
            "language": lang,
            "confidence": round(confidence, 3),
            "segments": [
                {
                    "start": c["timestamp"][0],
                    "end":   c["timestamp"][1],
                    "text":  c["text"].strip()
                }
                for c in chunks
            ],
            "model_used": "whisper-darija-lora"
        }