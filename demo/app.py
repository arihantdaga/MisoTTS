"""TTS demo web app.

Run (after converting at least one MLX model):

    MISO_TTS_TOKENIZER=unsloth/Llama-3.2-1B uv run uvicorn demo.app:app --port 7860

Then open http://localhost:7860

The app is provider-agnostic: it only talks to demo.providers.TTSProvider.
Switch engines with TTS_PROVIDER=<name>.
"""

import io
import os
import time

os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("NO_TORCH_COMPILE", "1")

import soundfile
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from demo.providers import get_provider

app = FastAPI(title="TTS Demo")
provider = get_provider(os.environ.get("TTS_PROVIDER", "misotts"))


class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=600)
    model: str
    voice: str = "speaker-0"
    max_seconds: float = Field(default=15.0, gt=0, le=30)


@app.get("/api/provider")
def api_provider():
    return {"name": provider.name}


@app.get("/api/models")
def api_models():
    return [vars(m) for m in provider.list_models()]


@app.get("/api/voices")
def api_voices(model: str):
    return [vars(v) for v in provider.list_voices(model)]


@app.post("/api/tts")
def api_tts(req: TTSRequest):
    models = {m.id for m in provider.list_models()}
    if req.model not in models:
        raise HTTPException(404, f"Unknown model {req.model!r}. "
                                 "Convert one with: uv run python -m miso_mlx.convert")
    t0 = time.time()
    try:
        sample_rate, audio = provider.synthesize(
            req.text, req.model, req.voice, max_seconds=req.max_seconds
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    elapsed = time.time() - t0

    buf = io.BytesIO()
    soundfile.write(buf, audio, sample_rate, format="WAV")
    return Response(
        content=buf.getvalue(),
        media_type="audio/wav",
        headers={
            "X-Generation-Seconds": f"{elapsed:.2f}",
            "X-Audio-Seconds": f"{len(audio) / sample_rate:.2f}",
        },
    )


app.mount("/", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "static"),
                           html=True), name="static")
