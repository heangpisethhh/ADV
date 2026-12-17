FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_TELEMETRY=1

RUN apt-get update && apt-get install -y --no-install-recommends git libsndfile1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1) Python libraries (CPU PyTorch)  — cached unless requirements.txt changes
COPY requirements.txt .
RUN pip install -r requirements.txt

# 2) Spark-TTS source code, same commit as the Colab notebook
RUN git clone https://github.com/SparkAudio/Spark-TTS /opt/Spark-TTS \
    && git -C /opt/Spark-TTS checkout --quiet 2f1ea9082400547242641f5271b6f941c9f439d1

# 3) Base model (BiCodec "mouth" + wav2vec2 + base LLM "brain"), baked into the image
RUN python -c "from huggingface_hub import snapshot_download; \
snapshot_download('SparkAudio/Spark-TTS-0.5B', local_dir='/models/Spark-TTS-0.5B')"

# 4) Fixes added after the first build (kept as late layers so the 4 GB model isn't re-downloaded)
#    - libgomp1: OpenMP runtime needed by torch/torchaudio on ARM (Apple Silicon)
#    - torch>=2.6: transformers 4.57 refuses to load .bin weights (wav2vec2) on older torch
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu torch==2.6.0 torchaudio==2.6.0

# 5) Our server
COPY app.py .
COPY static/ static/

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s \
    CMD curl -fs http://localhost:8000/health | grep -q '"ok"' || exit 1

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
