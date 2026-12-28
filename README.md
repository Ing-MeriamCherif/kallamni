# Kallamni (كلّمني, "talk to me")

A voice assistant for Tunisian Darija, French and English. Speech recognition, the
language model and the voices all run on your own machine.

```
recording → Whisper → Ollama → XTTS or Piper → spoken reply
```

| Step | Darija and mixed speech | French and English |
|---|---|---|
| Speech to text | Whisper large-v3-turbo with a [Darija LoRA](https://huggingface.co/anaszil/whisper-large-v3-turbo-darija) | Whisper medium |
| Reply | Gemma 3 4B through Ollama | Gemma 3 4B through Ollama |
| Text to speech | [XTTS Darija](https://huggingface.co/medmac01/darija_xtt_2.0) | [Piper](https://huggingface.co/rhasspy/piper-voices) |

Whisper picks between the three languages. When it is unsure, the Darija model is used.

## Run it

You need Python 3.11 or 3.12 and [Ollama](https://ollama.com). An NVIDIA GPU is strongly
recommended for Darija; French and English also work on a CPU.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
ollama pull gemma3:4b
uvicorn main:app
```

Open http://localhost:8000 and press **Speak**. The speech models (about 9 GB) download
the first time each language is used. After that, no internet connection is needed.

### Docker

```bash
docker compose up --build -d
docker compose exec ollama ollama pull gemma3:4b
```

For an NVIDIA GPU, install the NVIDIA Container Toolkit and add
`-f docker-compose.yml -f docker-compose.gpu.yml` after `docker compose`.
Set `PORT` to use a port other than 8000.

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/voice` | Send a recording as the form field `audio`, with an optional `session_id` |
| `POST` | `/api/chat` | Send JSON: `text`, with optional `session_id` and `speak` |
| `GET` | `/api/audio/{name}` | Get a spoken reply |
| `DELETE` | `/api/sessions/{id}` | Forget a conversation |
| `GET` | `/health` | Check Ollama and the model |

```bash
curl -F audio=@question.wav http://localhost:8000/api/voice
```

Send the returned `session_id` again to continue a conversation. Full reference: `/docs`.

## Settings

Copy `.env.example` to `.env`. The most useful settings:

- `OLLAMA_MODEL`: any chat model you have in Ollama.
- `WHISPER_FAST_MODEL`: `medium` by default. `base` is faster but misheard common French words
  in testing.
- `LOW_VRAM`: moves models off the GPU between steps, so all three fit in 6 GB. It is
  automatic below 10 GB.
- `TTS_ALLOW_CLOUD`: off by default. If on, French and English replies are sent to Microsoft
  or Google when the local voice fails.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests replace the models with fakes, so they need no GPU.

## Limits

- The Darija speech recognition model was trained on Moroccan Darija, so Tunisian words can be
  misheard.
- French words inside a Darija sentence are sometimes dropped by the recogniser.
- Gemma 3 4B writes short, sometimes clumsy Tunisian. A larger model set in `OLLAMA_MODEL` should
  do better if your GPU has room.
- With every model loaded, the server uses about 6 GB of RAM. On a 6 GB GPU, a Darija reply
  takes about 12 to 14 seconds.
- Conversations are kept in memory and are lost when the server restarts.
- There is no login. Do not expose the server to the internet as it is.
- The Darija voice is based on XTTS v2, whose license does not allow commercial use. Its own
  model page states no license.
