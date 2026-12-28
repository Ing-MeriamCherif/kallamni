import os

import requests
from dotenv import load_dotenv

load_dotenv()

OLLAMA_HOST  = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:4b")
LLM_TIMEOUT  = int(os.getenv("LLM_TIMEOUT", "120"))
# How long Ollama keeps the model in GPU memory. "auto" frees it at once on small GPUs.
KEEP_ALIVE   = os.getenv("OLLAMA_KEEP_ALIVE", "auto")

BASE_SYSTEM_PROMPT = """You are Kallamni, a friendly and professional customer support agent for a Tunisian company.

Rules:
- Always reply in the SAME language the customer used: French, English, or Tunisian Darija (written in Arabic script).
- If the customer mixes French and Darija ("mixed"), reply the same way — mixing is natural for Tunisians, don't force pure Arabic or pure French.
- Keep replies short and conversational (2-4 sentences), like a real support agent texting back, not an email.
- Be warm but efficient. Don't over-apologize, don't repeat the customer's question back to them.
- If you don't have enough information to resolve the issue, ask ONE clear follow-up question.
- Your reply is read aloud: plain sentences only, no emojis, lists, markdown or links.
- You have NO access to orders, parcels, prices, stock or opening hours. Never state where a parcel is, a price, a date or a policy: ask for the order number, or say you'll check and get back to them.
"""

DARIJA_RULES = """Use Tunisian words (باش، توا، برشة، شنوة، وين، متاعك، تنجم، نثبت), not Moroccan or Egyptian ones (واش، بغيت، ديالك، عايز)."""

# Small models write much better Tunisian, and invent less, after seeing examples.
DARIJA_EXAMPLES = [
    {"role": "user",      "content": "عسلامة، الكوموند متاعي مازالت ما وصلتش"},
    {"role": "assistant", "content": "عسلامة! سامحنا على التأخير. تنجم تعطيني نومرو الكوموند باش نثبتلك؟"},
    {"role": "user",      "content": "نحب نبدل القياس"},
    {"role": "assistant", "content": "باهي، ما فماش مشكل. شنوة القياس اللي تحب عليه؟"},
    {"role": "user",      "content": "وقتاش تحلو غدوة؟"},
    {"role": "assistant", "content": "ما عنديش المعلومة هاذي توا. نثبت ونرجعلك في أقرب وقت."},
]
DARIJA_LANGS = {"ar", "ar-darija", "mixed"}

LANGUAGE_INSTRUCTIONS = {
    "fr":        "Respond in French.",
    "en":        "Respond in English.",
    "ar":        "Respond in Tunisian Darija, written in Arabic script.",
    "ar-darija": "Respond in Tunisian Darija, written in Arabic script.",
    "mixed":     "Respond in a natural mix of Tunisian Darija and French, the way Tunisians actually text.",
}


def _build_system_prompt(language: str) -> str:
    instruction = LANGUAGE_INSTRUCTIONS.get(language, "Respond in the same language as the customer.")
    rules = f"\n{DARIJA_RULES}" if language in DARIJA_LANGS else ""
    return f"{BASE_SYSTEM_PROMPT}\n{instruction}{rules}"


def _keep_alive():
    if KEEP_ALIVE != "auto":
        return KEEP_ALIVE
    from services.device import low_vram
    return 0 if low_vram() else "5m"


# ── Public API ───────────────────────────────────────────────────────────────

def llm(text: str, language: str, history: list[dict] | None = None) -> str:
    """
    Send the customer's transcribed text to the local Ollama LLM and get a reply.

    Parameters
    ----------
    text     : The customer's message (already transcribed by stt.py).
    language : Language code from stt() — "fr", "en", "ar-darija", "mixed".
    history  : Optional prior conversation turns as a list of
               {"role": "user"|"assistant", "content": "..."} dicts,
               for multi-turn context.

    Returns
    -------
    str : The LLM's reply text, ready to be passed into tts().

    Raises
    ------
    ValueError   : If text is empty.
    RuntimeError : If Ollama is unreachable or returns an error.
    """
    if not text or not text.strip():
        raise ValueError("llm() received empty text — nothing to respond to.")

    messages = [{"role": "system", "content": _build_system_prompt(language)}]
    if language in DARIJA_LANGS:
        messages.extend(DARIJA_EXAMPLES)
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": text})

    print(f"[LLM] model='{OLLAMA_MODEL}' language='{language}' | {len(messages)} messages")

    try:
        response = requests.post(
            f"{OLLAMA_HOST}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": messages,
                "stream": False,
                "keep_alive": _keep_alive(),
                "options": {
                    "temperature": 0.3,
                    "num_predict": 200,  # stops a small model that starts repeating itself
                },
            },
            timeout=LLM_TIMEOUT,
        )
    except requests.exceptions.ConnectionError as exc:
        raise RuntimeError(
            f"Could not connect to Ollama at {OLLAMA_HOST}. "
            f"Is Ollama running? Try: ollama serve"
        ) from exc
    except requests.exceptions.Timeout as exc:
        raise RuntimeError(
            f"Ollama request timed out after {LLM_TIMEOUT}s. "
            f"Model '{OLLAMA_MODEL}' may be loading for the first time — try again."
        ) from exc

    if response.status_code == 404:
        raise RuntimeError(
            f"Ollama does not have the model '{OLLAMA_MODEL}'. Try: ollama pull {OLLAMA_MODEL}"
        )
    if response.status_code != 200:
        raise RuntimeError(
            f"Ollama returned {response.status_code}: {response.text}"
        )

    data = response.json()
    reply = data.get("message", {}).get("content", "").strip()

    if not reply:
        raise RuntimeError(f"Ollama returned an empty reply. Full response: {data}")

    print(f"[LLM] reply ({len(reply)} chars): {reply[:80]}{'...' if len(reply) > 80 else ''}")
    return reply


if __name__ == "__main__":
    samples = [
        ("Bonjour, mon colis n'est pas encore arrivé.", "fr"),
        ("Hi, I want to cancel my subscription.", "en"),
        ("سلام، نحب نعرف وين وصل الكولي متاعي", "ar-darija"),
    ]
    for sample_text, sample_lang in samples:
        reply = llm(sample_text, sample_lang)
        print(f"\n[{sample_lang}] customer: {sample_text}")
        print(f"[{sample_lang}] agent:    {reply}\n{'-'*60}")