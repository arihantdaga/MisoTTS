<div align="center">

<img src="images/repo_banner.png" alt="Miso TTS 8B" width="100%">

# Miso TTS 8B

### State-of-the-Art Text-to-Speech Model

<p>
  <a href="https://misolabs.ai"><img alt="Website" src="https://img.shields.io/badge/Website-misolabs.ai-black?style=for-the-badge"></a>
  <a href="https://huggingface.co/MisoLabs/MisoTTS"><img alt="Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-MisoTTS-yellow?style=for-the-badge"></a>
  <a href="https://github.com/MisoLabsAI"><img alt="GitHub" src="https://img.shields.io/badge/GitHub-MisoLabsAI-181717?style=for-the-badge&logo=github&labelColor=555555"></a>
  <a href="https://x.com/MisoLabsAI"><img alt="X" src="https://img.shields.io/badge/-MisoLabsAI-181717?style=for-the-badge&logo=x&labelColor=555555"></a>
</p>

<p>
  <a href="#quickstart">Quickstart</a> |
  <a href="#model-introduction">Model Introduction</a> |
  <a href="#model-summary">Model Summary</a> |
  <a href="#usage">Usage</a> |
  <a href="#safety">Safety</a>
</p>

</div>

---

## Quickstart

To quickly try the model, you can use the demo hosted on our [landing page](https://misolabs.ai)
at misolabs.ai. To try it locally, follow the instructions below.

If you do not have `uv` installed yet:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then clone the repository and create the environment:

```bash
git clone https://github.com/MisoLabsAI/MisoTTS.git
cd MisoTTS
uv sync --python 3.10
source .venv/bin/activate
```

Then run the example conversation. By default, `run_misotts.py` loads the public
model from [MisoLabs/MisoTTS](https://huggingface.co/MisoLabs/MisoTTS) and
downloads it into the Hugging Face cache if it is not already present on your
machine:

```bash
uv run python run_misotts.py
```

The script writes `full_conversation.wav` in the repository root.

With `pip` instead of `uv`:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -e .
python run_misotts.py
```

---

## Model Introduction

Miso TTS 8B is a text-to-dialogue RVQ Transformer inspired by the Sesame CSM architecture. It
generates Mimi audio codes from text and optional audio context, using a large
Llama 3.2-style backbone and a smaller autoregressive audio decoder. To find out more
about the architecture, read [our blog post](https://misolabs.ai/blog/miso-tts-8b).

The model is designed for high-quality conversational speech generation.
This repository contains the inference
code, model definition, and setup instructions for running Miso TTS locally.

> **Language support:** Miso TTS 8B currently supports **English only**.

---

## Model Summary

| Item                | Value           |
| ------------------- | --------------- |
| Model               | Miso TTS 8B     |
| Organization        | Miso Labs       |
| Task                | Text-to-speech  |
| Architecture        | RVQ Transformer |
| Backbone            | `llama-8B`      |
| Audio decoder       | `llama-300M`    |
| Text vocabulary     | `128,256`       |
| Audio vocabulary    | `2,051`         |
| Audio codebooks     | `32`            |
| Audio tokenizer     | Mimi            |
| Max sequence length | `2,048`         |
| Languages           | English only    |

### Architecture

Miso TTS 8B uses two transformer components:

- A large backbone transformer that consumes text/audio-frame embeddings.
- A smaller decoder transformer that autoregressively predicts higher-order
  audio codebooks within each frame.

The backbone accepts interleaved text and audio tokens, allowing it to condition its generations on
the conversation history.

---

## Usage

### Python

```python
import soundfile
import torch

from generator import load_miso_8b

device = "cuda" if torch.cuda.is_available() else "cpu"

generator = load_miso_8b(
    device=device,
    model_path_or_repo_id="MisoLabs/MisoTTS",
)

audio = generator.generate(
    text="Hello from Miso.",
    speaker=0,
    context=[],
    max_audio_length_ms=10_000,
)

soundfile.write("miso.wav", audio.cpu().numpy(), generator.sample_rate)
```

### Prompted generation

Miso TTS can condition on prior audio for voice cloning.
This is optional; the quickstart example above runs without
prompt audio.

```python
import soundfile
import torch
import torchaudio

from generator import Segment, load_miso_8b

generator = load_miso_8b(device="cuda")

prompt_data, sample_rate = soundfile.read("prompt.wav", dtype="float32")
prompt_audio = torch.from_numpy(prompt_data)
if prompt_audio.ndim > 1:
    prompt_audio = prompt_audio.mean(dim=1)
prompt_audio = torchaudio.functional.resample(
    prompt_audio,
    orig_freq=sample_rate,
    new_freq=generator.sample_rate,
)

context = [
    Segment(
        speaker=0,
        text="This is the transcript for the prompt audio.",
        audio=prompt_audio,
    )
]

audio = generator.generate(
    text="This is the next sentence to synthesize.",
    speaker=0,
    context=context,
    max_audio_length_ms=10_000,
)
```

---

## Weights

The model weights are hosted publicly on Hugging Face:

```bash
uv run python run_misotts.py
```

The default model repository is
[MisoLabs/MisoTTS](https://huggingface.co/MisoLabs/MisoTTS). The first run
downloads the model automatically through Hugging Face Hub; later runs reuse the
cached copy.

The first run also downloads the SilentCipher watermarking model from
`sony/silentcipher`. If that separate download times out, rerun the command; the
Hugging Face cache resumes from files that already completed.

The text tokenizer defaults to `meta-llama/Llama-3.2-1B`, which is a gated
repository. If your access request is still pending, point the loader at an
ungated mirror of the same tokenizer:

```bash
MISO_TTS_TOKENIZER=unsloth/Llama-3.2-1B uv run python run_misotts.py
```

---

## System Requirements

Miso TTS 8B is a **large** model (~8.2B parameters across the backbone, audio
decoder, embeddings, and heads). It is **not** a lightweight CPU model — plan for
a high-VRAM GPU for interactive use.

> **Latency note:** Public discussions of `110 ms` latency refer to the hosted
> production API's time-to-first-byte (TTFB) on H100-class hardware, not to the
> unoptimized local inference path in this repository. Expect materially slower
> startup and generation latency on consumer or workstation GPUs.

The numbers below are approximate and cover the model weights plus headroom for
the Mimi codec, the SilentCipher watermarker, the KV cache, and activations.

| Precision        | Weights (approx.) | Recommended VRAM | Example GPUs                       |
| ---------------- | ----------------- | ---------------- | ---------------------------------- |
| `bfloat16`/`fp16`| ~16 GB            | **24 GB**        | RTX 3090 / 4090, A5000, L4 (24 GB) |
| `float32`        | ~33 GB            | **40 GB+**       | A100 40 GB, A6000 48 GB, H100      |

**CPU:** inference runs but is slow. Budget at least ~20 GB RAM for `bfloat16`
and ~40 GB for `float32`.

**Disk:** the first run downloads ~30–40 GB total — the model checkpoint plus the
Mimi codec, the SilentCipher watermarker, and the Llama 3.2 tokenizer — into the
Hugging Face cache. Make sure you have the free space before starting.

GPU inference defaults to `torch.bfloat16`. A 24 GB card comfortably fits the
bf16 weights; smaller consumer GPUs (4–16 GB) are not sufficient for the full
model.

### Apple Silicon (MPS)

`run_misotts.py` automatically selects the MPS backend on Apple Silicon Macs.
The model, the Mimi codec, and sampling all run natively on the GPU in
`bfloat16`; only the SilentCipher watermarker runs on CPU (its kernels are not
yet implemented in the MPS backend). Requirements:

- macOS 14+ (for `bfloat16` MPS support) and a Mac with at least **32 GB** of
  unified memory — the bf16 weights alone are ~16 GB.
- `PYTORCH_ENABLE_MPS_FALLBACK=1` is set automatically by `run_misotts.py` as a
  safety net; export it yourself if you call `load_miso_8b(device="mps")` from
  your own script.

Expect generation to be much slower than on a data-center GPU: this inference
path issues 32 small sequential decoder passes per 80 ms audio frame, which is
dominated by kernel-dispatch overhead on MPS.

### MLX (recommended on Apple Silicon)

The `miso_mlx` package runs the backbone and audio decoder natively on
Apple Silicon via [MLX](https://github.com/ml-explore/mlx), which is several
times faster than the PyTorch MPS path. The Mimi codec and the watermarker
still run through PyTorch. One-time conversion (downloads the checkpoint if
needed; the published checkpoint is fp32 and is cast to bf16 before
quantization):

```bash
uv run python -m miso_mlx.convert --bits 8        # ~8.2 GB, near-lossless
uv run python -m miso_mlx.convert --bits 4        # ~4.5 GB, fastest
uv run python -m miso_mlx.convert --no-quantize   # ~16 GB bf16
```

Then:

```bash
MISO_TTS_MLX_MODEL=miso-tts-8b-mlx-q8 uv run python run_misotts_mlx.py
```

Measured on an M4 Max 64 GB (steady-state, per 80 ms audio frame; the
real-time factor is generation time over audio duration, lower is better):

| Pipeline          | Load time | ms / frame | RTF       |
| ----------------- | --------- | ---------- | --------- |
| PyTorch MPS bf16  | ~85 s     | ~936       | 11.7x     |
| MLX bf16          | 6.9 s     | 180        | 2.25x     |
| MLX 8-bit         | 4.7 s     | 83         | **1.04x** |
| MLX 4-bit         | 2.7 s     | 62         | **0.78x** |

8-bit is effectively realtime and tracks the bf16 logits closely; 4-bit is
faster than realtime but audibly changes the output on some prompts — listen
before choosing it.

### Demo web app

A small provider-agnostic web UI for trying the model lives in `demo/`:

```bash
uv sync --extra demo
MISO_TTS_TOKENIZER=unsloth/Llama-3.2-1B uv run uvicorn demo.app:app --port 7860
```

Open <http://localhost:7860>, pick a converted model and a voice, type text,
and listen. Voices are the model's native speaker ids plus cloned voices: drop
a `<name>.wav` and `<name>.txt` (its transcript) into `demo/voices/` and it
appears in the voice list as a CSM context prompt.

The backend only talks to the `TTSProvider` interface in
`demo/providers/base.py` (`list_models` / `list_voices` / `synthesize`), so a
different engine — Sesame CSM, a hosted API — is a drop-in: implement the
interface, register it in `demo/providers/__init__.py`, and select it with
`TTS_PROVIDER=<name>`.

---

## Safety

Miso TTS is a speech generation model. Do not use it to impersonate people,
create deceptive audio, commit fraud, or generate harmful content.

Generated audio is watermarked by default. If you deploy this model in another
application, use your own private watermark key and keep it secret.

---

## Links

- Website: [misolabs.ai](https://misolabs.ai)
- Hugging Face: [MisoLabs/MisoTTS](https://huggingface.co/MisoLabs/MisoTTS)
- GitHub: [MisoLabsAI](https://github.com/MisoLabsAI)
- X: [@MisoLabsAI](https://x.com/MisoLabsAI)
