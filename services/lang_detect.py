"""Language decisions shared by speech and text input. No heavy imports here."""
import re

SUPPORTED = ("fr", "en", "ar-darija", "mixed")

_ARABIC = re.compile(r"[\u0600-\u06FF]")
_LATIN = re.compile(r"[a-zA-ZÀ-ÿ]")
# Arabizi writes Arabic sounds as digits inside words: 3lech, a7na, wa9tech.
# The rule must not match ordinary tokens such as mp3, 3rd, 5min or 9am.
_ARABIZI = re.compile(
    r"\b(?:[a-z]+[379][a-z]+|[a-z]{2,}7|[3579](?!min|mois|jours|days|hours)[a-z]{3,})\b"
)
_DARIJA_WORDS = {
    "aslema", "ahla", "nheb", "n7eb", "nrajew", "njib", "nchouf",
    "naamel", "nkallm", "tawa", "bch", "bech", "mrigel", "yezzi", "barcha",
    "mazel", "belhak", "chnowa", "chnia", "chneya", "kifech", "winou",
    "emnin", "ena", "enti", "zouz", "mouch", "famma", "fama", "aandi",
}


def _script_counts(text: str) -> tuple[int, int]:
    return len(_ARABIC.findall(text)), len(_LATIN.findall(text))


def has_darija_markers(text: str) -> bool:
    """True if Latin-script text contains Tunisian words written in Arabizi."""
    lowered = text.lower()
    words = set(re.findall(r"[a-zà-ÿ0-9]+", lowered))
    if words & _DARIJA_WORDS:
        return True
    return bool(_ARABIZI.search(lowered))


def refine_language(lang: str, text: str) -> str:
    """Correct a base language ("fr", "en", "ar") using the text itself."""
    arabic, latin = _script_counts(text)
    if arabic:
        # A stray Latin word or brand name does not make a sentence mixed.
        return "mixed" if latin > 0.3 * (arabic + latin) else "ar-darija"
    if has_darija_markers(text):
        return "mixed"
    if lang in ("fr", "en"):
        return lang
    return "ar-darija" if lang == "ar" else "fr"


_EN_WORDS = {"the", "is", "are", "i", "you", "my", "hello", "hi", "please", "what", "where",
             "how", "want", "and", "to", "thanks", "order", "can", "help", "it", "not"}
_FR_WORDS = {"le", "la", "les", "je", "vous", "mon", "ma", "bonjour", "merci", "est", "où",
             "comment", "et", "un", "une", "des", "pas", "tu", "pour", "salut", "de", "en"}


def detect_text_language(text: str) -> str:
    """Detect the language of typed text."""
    return refine_language(_french_or_english(text), text)


def _french_or_english(text: str) -> str:
    # Common words first: langdetect is unreliable on short messages.
    words = re.findall(r"[a-zà-ÿ]+", text.lower())
    en, fr = (sum(w in known for w in words) for known in (_EN_WORDS, _FR_WORDS))
    if en != fr:
        return "en" if en > fr else "fr"

    from langdetect import DetectorFactory, LangDetectException, detect_langs
    DetectorFactory.seed = 0  # langdetect is random without a seed
    try:
        scores = {r.lang: r.prob for r in detect_langs(text)}
    except LangDetectException:  # only digits or punctuation
        return "fr"
    return "en" if scores.get("en", 0) > scores.get("fr", 0) else "fr"


def pick_spoken_language(probs: dict[str, float], threshold: float) -> tuple[str, float]:
    """
    Choose between French, English and Arabic from Whisper's probabilities.

    Whisper knows ~100 languages and often labels Darija as another one, so only
    the three supported languages compete. An unsure result goes to Arabic, which
    selects the Darija model.
    """
    scores = {k: probs.get(k, 0.0) for k in ("ar", "fr", "en")}
    total = sum(scores.values())
    if total <= 0:
        return "ar", 0.0
    best = max(scores, key=scores.get)
    confidence = scores[best] / total
    if best != "ar" and confidence < threshold:
        return "ar", scores["ar"] / total
    return best, confidence
