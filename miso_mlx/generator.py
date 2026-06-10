"""Hybrid MisoTTS generator: MLX transformer + PyTorch Mimi/watermarker.

The per-frame autoregressive loop runs in MLX. Text tokenization, the Mimi
codec (used once per context segment and once per utterance), and the
SilentCipher watermarker (CPU-only ops) stay in PyTorch.
"""

from typing import List

import mlx.core as mx
import numpy as np
import torch
import torchaudio
from huggingface_hub import hf_hub_download

from generator import (
    Segment,
    load_llama3_tokenizer,
    tokenize_audio,
    tokenize_text_segment,
)
from moshi_compat import patch_bitsandbytes_import_for_unquantized_layers
from watermarking import MISO_TTS_WATERMARK, load_watermarker, watermark

from .models import Model, load_model

patch_bitsandbytes_import_for_unquantized_layers()

from moshi.models import loaders  # noqa: E402  (after the patch, as in generator.py)


class MLXGenerator:
    def __init__(self, model: Model, mimi_device: str = "cpu"):
        self._model = model
        self._text_tokenizer = load_llama3_tokenizer()
        self._frame_size = model.config.audio_num_codebooks + 1

        self.mimi_device = torch.device(mimi_device)
        mimi_weight = hf_hub_download(loaders.DEFAULT_REPO, loaders.MIMI_NAME)
        mimi = loaders.get_mimi(mimi_weight, device=self.mimi_device)
        mimi.set_num_codebooks(model.config.audio_num_codebooks)
        self._audio_tokenizer = mimi

        self._watermarker = load_watermarker(device="cpu")
        self.sample_rate = mimi.sample_rate

    def _tokenize_segment(self, segment: Segment):
        text_tokens, text_masks = tokenize_text_segment(
            self._text_tokenizer, segment.text, segment.speaker,
            self._frame_size, self.mimi_device,
        )
        audio_tokens, audio_masks = tokenize_audio(
            self._audio_tokenizer, segment.audio, self._frame_size, self.mimi_device
        )
        return (torch.cat([text_tokens, audio_tokens], dim=0),
                torch.cat([text_masks, audio_masks], dim=0))

    def generate(
        self,
        text: str,
        speaker: int,
        context: List[Segment],
        max_audio_length_ms: float = 90_000,
        temperature: float = 0.9,
        topk: int = 50,
    ) -> torch.Tensor:
        self._model.reset_caches()

        max_generation_len = int(max_audio_length_ms / 80)
        tokens, tokens_mask = [], []
        for segment in context:
            t, m = self._tokenize_segment(segment)
            tokens.append(t)
            tokens_mask.append(m)
        t, m = tokenize_text_segment(
            self._text_tokenizer, text, speaker, self._frame_size, self.mimi_device
        )
        tokens.append(t)
        tokens_mask.append(m)

        prompt = torch.cat(tokens, dim=0).long().cpu().numpy()
        prompt_mask = torch.cat(tokens_mask, dim=0).bool().cpu().numpy()

        max_seq_len = 2048
        if prompt.shape[0] >= max_seq_len - max_generation_len:
            raise ValueError(
                f"Inputs too long, must be below max_seq_len - max_generation_len: "
                f"{max_seq_len - max_generation_len}"
            )

        curr_tokens = mx.array(prompt.astype(np.int32))[None]          # (1, S, K+1)
        curr_mask = mx.array(prompt_mask)[None]                        # (1, S, K+1)

        samples = []
        zeros_col_t = mx.zeros((1, 1), dtype=mx.int32)
        zeros_col_m = mx.zeros((1, 1), dtype=mx.bool_)
        for _ in range(max_generation_len):
            frame = self._model.generate_frame(curr_tokens, curr_mask, temperature, topk)
            if not mx.any(frame).item():
                break  # eos (all-zero frame)
            samples.append(np.array(frame))

            curr_tokens = mx.concatenate([frame, zeros_col_t], axis=1)[:, None, :]
            curr_mask = mx.concatenate(
                [mx.ones_like(frame).astype(mx.bool_), zeros_col_m], axis=1
            )[:, None, :]

        if not samples:
            raise RuntimeError("Model produced EOS on the first frame")

        stacked = torch.from_numpy(np.stack(samples)).long()           # (T, 1, K)
        stacked = stacked.permute(1, 2, 0).to(self.mimi_device)        # (1, K, T)
        audio = self._audio_tokenizer.decode(stacked).squeeze(0).squeeze(0)

        audio = audio.cpu()
        audio, wm_sample_rate = watermark(
            self._watermarker, audio, self.sample_rate, MISO_TTS_WATERMARK
        )
        audio = torchaudio.functional.resample(
            audio, orig_freq=wm_sample_rate, new_freq=self.sample_rate
        )
        return audio


def load_miso_8b_mlx(model_dir: str, mimi_device: str = "cpu") -> MLXGenerator:
    model = load_model(model_dir)
    return MLXGenerator(model, mimi_device=mimi_device)
