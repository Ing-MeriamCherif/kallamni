FROM python:3.12-slim

# "cpu" gives a much smaller image. Use cu128 for NVIDIA GPUs.
ARG TORCH_VARIANT=cpu

WORKDIR /app
RUN apt-get update \
 && apt-get install -y --no-install-recommends libsndfile1 libgomp1 \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.8.0 torchaudio==2.8.0 \
      --index-url https://download.pytorch.org/whl/${TORCH_VARIANT} \
 && pip install --no-cache-dir -r requirements.txt

COPY main.py .
COPY routers routers
COPY services services
COPY static static

# Models are downloaded on first use and kept in the /data volume.
ENV HF_HOME=/data/huggingface TTS_MODELS_DIR=/data/darija_tts TEMP_AUDIO_DIR=/tmp/kallamni PYTHONUNBUFFERED=1
RUN useradd --create-home app && mkdir /data && chown app /data
USER app
VOLUME /data
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
