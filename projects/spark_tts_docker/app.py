"""
Spark-TTS Khmer — FastAPI server.

  Brain : the LLM (Qwen-based, ~0.5B)  -> turns text into BiCodec sound tokens
  Mouth : BiCodec decoder              -> turns those tokens into a waveform

Endpoints
  GET  /health        -> is the model loaded?
  POST /tts           -> {"text": "..."}  returns audio/wav
  GET  /docs          -> Swagger UI to try it in the browser
"""

import io
import json
import os
import re
import sys
import time
from contextlib import asynccontextmanager
from typing import Literal, Optional

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer

# Spark-TTS source code (cloned into the image by the Dockerfile)
sys.path.append(os.getenv("SPARKTTS_CODE", "/opt/Spark-TTS"))
from sparktts.models.audio_tokenizer import BiCodecTokenizer  # noqa: E402

# ------------------------------------------------------------------ config
# BASE_DIR : full Spark-TTS-0.5B folder (BiCodec + wav2vec2 + LLM). Baked into the image.
# LLM_DIR  : which "brain" to use. Default = base model.
#            After retraining, mount your fine-tuned model and point LLM_DIR at it.
# VOICE_FILE: optional voice.json (32 global tokens) -> same speaker every time.
BASE_DIR = os.getenv("BASE_DIR", "/models/Spark-TTS-0.5B")
LLM_DIR = os.getenv("LLM_DIR", f"{BASE_DIR}/LLM")
VOICE_FILE = os.getenv("VOICE_FILE", os.path.join(LLM_DIR, "voice.json"))
MAX_CHARS = int(os.getenv("MAX_CHARS", "500"))
torch.set_num_threads(int(os.getenv("TORCH_THREADS", str(os.cpu_count() or 4))))

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
S = {}  # loaded state: model, tokenizer, codec, sr, voice


def load():
    t0 = time.time()
    print(f"[load] device={DEVICE}  LLM_DIR={LLM_DIR}  BASE_DIR={BASE_DIR}", flush=True)
    tok = AutoTokenizer.from_pretrained(LLM_DIR)
    model = AutoModelForCausalLM.from_pretrained(LLM_DIR, dtype=torch.float32).to(DEVICE).eval()
    codec = BiCodecTokenizer(BASE_DIR, DEVICE)

    voice = None
    if os.path.isfile(VOICE_FILE):
        voice = [str(int(x)) for x in json.load(open(VOICE_FILE))]
        assert len(voice) == 32, f"voice.json must hold 32 tokens, got {len(voice)}"
        print(f"[load] fixed voice from {VOICE_FILE}", flush=True)
    else:
        print("[load] no voice.json -> using gender/pitch/speed control", flush=True)

    end_ids = [tok.convert_tokens_to_ids(t) for t in ("<|end_semantic_token|>", "<|im_end|>")]
    end_ids = [i for i in end_ids if i is not None and i != tok.unk_token_id]
    if tok.eos_token_id is not None:
        end_ids.append(tok.eos_token_id)

    S.update(model=model, tok=tok, codec=codec, voice=voice, end_ids=end_ids,
             sr=codec.config.get("sample_rate", 16000))
    print(f"[load] ready in {time.time() - t0:.1f}s", flush=True)


# ------------------------------------------------------------------ inference
LEVEL = {"very_low": 0, "low": 1, "moderate": 2, "high": 3, "very_high": 4}
GENDER = {"female": 0, "male": 1}


def build_prompt(text, gender, pitch, speed):
    if S["voice"]:  # fixed voice: same format your notebook trained with
        g = "".join(f"<|bicodec_global_{i}|>" for i in S["voice"])
        return ("<|task_tts|><|start_content|>" + text + "<|end_content|>"
                "<|start_global_token|>" + g + "<|end_global_token|><|start_semantic_token|>")
    return ("<|task_controllable_tts|><|start_content|>" + text + "<|end_content|>"
            f"<|start_style_label|><|gender_{GENDER[gender]}|><|pitch_label_{LEVEL[pitch]}|>"
            f"<|speed_label_{LEVEL[speed]}|><|end_style_label|>")


@torch.inference_mode()
def tts_sentence(text, gender, pitch, speed, temperature, top_k, top_p, max_new_tokens=1500):
    tok, model = S["tok"], S["model"]
    enc = tok([build_prompt(text, gender, pitch, speed)], return_tensors="pt").to(DEVICE)
    inputs = {"input_ids": enc.input_ids, "attention_mask": enc.attention_mask}

    for _attempt in range(3):  # sampling can occasionally give a broken voice -> retry
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True,
                             temperature=temperature, top_k=top_k, top_p=top_p,
                             repetition_penalty=1.05, eos_token_id=S["end_ids"],
                             pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        gen = tok.decode(out[0, enc.input_ids.shape[1]:], skip_special_tokens=False)
        sem = [int(x) for x in re.findall(r"<\|bicodec_semantic_(\d+)\|>", gen)]
        glob = S["voice"] or re.findall(r"<\|bicodec_global_(\d+)\|>", gen)[:32]
        if sem and len(glob) == 32:
            break
    else:
        raise RuntimeError("model produced no usable audio tokens (try again / lower temperature)")

    wav = S["codec"].detokenize(
        torch.tensor([int(g) for g in glob]).long().unsqueeze(0).to(DEVICE),  # (1, 32)
        torch.tensor(sem).long().unsqueeze(0).to(DEVICE),                     # (1, N)
    )
    return np.asarray(wav, dtype=np.float32)


def synthesize(req):
    parts = [p.strip() for p in re.split(r"[។\n]+", req.text) if p.strip()]  # split Khmer sentences
    gap = np.zeros(int(0.15 * S["sr"]), dtype=np.float32)
    wavs = []
    for p in parts:
        wavs += [tts_sentence(p, req.gender, req.pitch, req.speed,
                              req.temperature, req.top_k, req.top_p), gap]
    return np.concatenate(wavs)


# ------------------------------------------------------------------ API
@asynccontextmanager
async def lifespan(_app):
    load()
    yield


app = FastAPI(title="Spark-TTS Khmer", lifespan=lifespan)
Level = Literal["very_low", "low", "moderate", "high", "very_high"]


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, examples=["ស្ពាន កំពង់"])
    gender: Literal["female", "male"] = "female"  # only used when there is no voice.json
    pitch: Level = "moderate"
    speed: Level = "moderate"
    temperature: float = Field(0.8, gt=0, le=2)
    top_k: int = Field(50, ge=1)
    top_p: float = Field(0.95, gt=0, le=1)


STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/health")
def health():
    return {"status": "ok" if "model" in S else "loading", "device": str(DEVICE),
            "llm_dir": LLM_DIR, "fixed_voice": bool(S.get("voice"))}


@app.post("/tts", responses={200: {"content": {"audio/wav": {}}}})
def tts(req: TTSRequest):
    if len(req.text) > MAX_CHARS:
        raise HTTPException(400, f"text too long (max {MAX_CHARS} chars)")
    t0 = time.time()
    try:
        wav = synthesize(req)
    except RuntimeError as e:
        raise HTTPException(500, str(e))
    buf = io.BytesIO()
    sf.write(buf, wav, S["sr"], format="WAV")
    secs = len(wav) / S["sr"]
    print(f"[tts] {len(req.text)} chars -> {secs:.2f}s audio in {time.time() - t0:.1f}s", flush=True)
    return Response(buf.getvalue(), media_type="audio/wav",
                    headers={"X-Audio-Seconds": f"{secs:.2f}"})
