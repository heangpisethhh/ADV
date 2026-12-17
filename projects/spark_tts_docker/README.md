# Spark-TTS Khmer — Docker deployment

FastAPI server that turns Khmer text into speech with Spark-TTS-0.5B, packaged in Docker.

```
text ──► LLM "brain" (Qwen 0.5B) ──► BiCodec tokens ──► BiCodec "mouth" ──► .wav
```

## Files

| File | What it does |
|---|---|
| `app.py` | FastAPI server: `/tts`, `/health`, `/docs` |
| `requirements.txt` | Python libs (CPU PyTorch, transformers, Spark-TTS deps) |
| `Dockerfile` | Builds the image: libs → Spark-TTS code → base model |
| `docker-compose.yml` | One-command run, mounts `./models` for the fine-tuned model |
| `models/` | (git-ignored) put the retrained model here |

## Run

```bash
docker compose up --build        # first build downloads ~4 GB, takes a while
```

Wait for `[load] ready` in the logs, then:

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/tts \
     -H "Content-Type: application/json" \
     -d '{"text": "ស្ពាន កំពង់"}' \
     -o out.wav
open out.wav
```

Or open http://localhost:8000/docs and try it in the browser.

## Use the fine-tuned Khmer model

By default the server uses the **base** Spark-TTS model (not trained on Khmer).
After retraining in Colab:

1. Put the saved model in `models/spark_tts_khmer/` (must contain `model.safetensors`,
   tokenizer files and optionally `voice.json` with the 32 voice tokens).
2. In `docker-compose.yml`, uncomment `LLM_DIR: /finetuned/spark_tts_khmer`.
3. `docker compose up` — no rebuild needed.

## Settings (environment variables)

| Var | Default | Meaning |
|---|---|---|
| `LLM_DIR` | base model's `LLM` | which brain to load |
| `VOICE_FILE` | `$LLM_DIR/voice.json` | fixed voice (32 global tokens); if missing, uses gender/pitch/speed |
| `MAX_CHARS` | 500 | max text length per request |
| `TORCH_THREADS` | all CPUs | CPU threads for inference |

Runs on CPU (Docker on macOS has no GPU access): expect a few seconds to ~20 s per sentence.
