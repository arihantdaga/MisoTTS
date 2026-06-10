"""MisoTTS MLX provider for the demo app.

Models are the converted `miso-tts-8b-mlx-*` directories in the repo root
(create them with `uv run python -m miso_mlx.convert`). Only one model is
kept in memory; switching evicts the previous one.

Voices:
- "speaker-N": the model's native speaker conditioning (no reference audio).
- Any `<name>.wav` + `<name>.txt` (transcript) pair in demo/voices/ becomes a
  cloned voice, used as a CSM context prompt for generation.
"""

import gc
import glob
import os
import threading

import numpy as np

from .base import ModelInfo, TTSProvider, VoiceInfo

VOICES_DIR = os.path.join(os.path.dirname(__file__), "..", "voices")
NATIVE_SPEAKERS = 4


class MisoTTSMLXProvider(TTSProvider):
    name = "misotts-mlx"

    def __init__(self):
        self._lock = threading.Lock()
        self._generator = None
        self._loaded_id = None

    def list_models(self) -> list[ModelInfo]:
        models = []
        for d in sorted(glob.glob("miso-tts-8b-mlx-*")):
            if os.path.isfile(os.path.join(d, "config.json")):
                tag = d.rsplit("-", 1)[-1]
                desc = {
                    "bf16": "full precision, highest fidelity (~16 GB)",
                    "q8": "8-bit, near-lossless, realtime (~8 GB)",
                    "q4": "4-bit, fastest, reduced quality (~4.5 GB)",
                }.get(tag, "")
                models.append(ModelInfo(id=d, name=f"MisoTTS 8B {tag}", description=desc))
        return models

    def list_voices(self, model_id: str) -> list[VoiceInfo]:
        voices = [
            VoiceInfo(id=f"speaker-{i}", name=f"Speaker {i}",
                      description="native speaker id (voice varies per generation)")
            for i in range(NATIVE_SPEAKERS)
        ]
        for wav in sorted(glob.glob(os.path.join(VOICES_DIR, "*.wav"))):
            stem = os.path.splitext(os.path.basename(wav))[0]
            if os.path.isfile(os.path.join(VOICES_DIR, f"{stem}.txt")):
                voices.append(VoiceInfo(id=f"clone-{stem}", name=stem,
                                        description="cloned from reference audio"))
        return voices

    def _get_generator(self, model_id: str):
        if self._loaded_id != model_id:
            import mlx.core as mx
            import torch

            from miso_mlx.generator import load_miso_8b_mlx

            self._generator = None
            self._loaded_id = None
            gc.collect()
            mx.clear_cache()
            mimi_device = "mps" if torch.backends.mps.is_available() else "cpu"
            self._generator = load_miso_8b_mlx(model_id, mimi_device=mimi_device)
            self._loaded_id = model_id
        return self._generator

    def _voice_context(self, voice_id: str, generator) -> tuple[int, list]:
        """Returns (speaker_id, context_segments) for the requested voice."""
        import soundfile
        import torch
        import torchaudio

        from generator import Segment

        if voice_id.startswith("speaker-"):
            return int(voice_id.split("-", 1)[1]), []

        if voice_id.startswith("clone-"):
            stem = voice_id.split("-", 1)[1]
            wav_path = os.path.join(VOICES_DIR, f"{stem}.wav")
            txt_path = os.path.join(VOICES_DIR, f"{stem}.txt")
            data, sr = soundfile.read(wav_path, dtype="float32")
            audio = torch.from_numpy(data)
            if audio.ndim > 1:
                audio = audio.mean(dim=1)
            audio = torchaudio.functional.resample(
                audio, orig_freq=sr, new_freq=generator.sample_rate
            )
            with open(txt_path) as f:
                transcript = f.read().strip()
            return 0, [Segment(speaker=0, text=transcript, audio=audio)]

        raise ValueError(f"Unknown voice: {voice_id}")

    def synthesize(
        self,
        text: str,
        model_id: str,
        voice_id: str,
        max_seconds: float = 15.0,
    ) -> tuple[int, np.ndarray]:
        with self._lock:
            generator = self._get_generator(model_id)
            speaker, context = self._voice_context(voice_id, generator)
            audio = generator.generate(
                text=text,
                speaker=speaker,
                context=context,
                max_audio_length_ms=max_seconds * 1000,
            )
            return generator.sample_rate, audio.cpu().numpy()
