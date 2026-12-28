import pytest

from services.lang_detect import detect_text_language, pick_spoken_language, refine_language


@pytest.mark.parametrize("text, expected", [
    ("Bonjour, mon colis n'est pas encore arrivé.", "fr"),  # used to be "mixed"
    ("Merci beaucoup", "fr"),
    ("Hi, I want to cancel my subscription.", "en"),
    ("My order from the 3rd is an mp3 player", "en"),
    ("Je vous attends dans 5min", "fr"),
    ("سلام، نحب نعرف وين وصل الكولي متاعي", "ar-darija"),
    ("نحب نعمل réclamation على la commande متاعي", "mixed"),
    ("aslema, nheb na3ref win wsol colis mte3i", "mixed"),
    ("3lech ma jech", "mixed"),
    ("12345", "fr"),
])
def test_typed_text(text, expected):
    assert detect_text_language(text) == expected


def test_arabic_script_wins_over_whisper_label():
    assert refine_language("fr", "عسلامة") == "ar-darija"


def test_unsupported_language_never_leaks_out():
    lang, _ = pick_spoken_language({"es": 0.9, "fr": 0.05, "ar": 0.01, "en": 0.01}, 0.85)
    assert lang in {"ar", "fr", "en"}


def test_unsure_result_uses_darija_model():
    assert pick_spoken_language({"fr": 0.5, "ar": 0.4, "en": 0.1}, 0.85)[0] == "ar"
    assert pick_spoken_language({"fr": 0.95, "ar": 0.03}, 0.85)[0] == "fr"
    assert pick_spoken_language({}, 0.85) == ("ar", 0.0)
