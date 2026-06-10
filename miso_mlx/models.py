"""MLX implementation of the MisoTTS transformer (backbone + RVQ decoder).

Only the hot per-frame loop lives here. Text tokenization, the Mimi codec,
and the watermarker stay in PyTorch (see miso_mlx/generator.py).

Weight layout matches the torchtune checkpoint 1:1 except RMSNorm parameters,
which torchtune names `.scale` and mlx names `.weight` (renamed in convert.py).
"""

import json
import math
import os
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn


@dataclass
class ModelArgs:
    backbone_flavor: str
    decoder_flavor: str
    text_vocab_size: int
    audio_vocab_size: int
    audio_num_codebooks: int


MISO_TTS_8B_CONFIG = ModelArgs(
    backbone_flavor="llama-8B",
    decoder_flavor="llama-300M",
    text_vocab_size=128_256,
    audio_vocab_size=2051,
    audio_num_codebooks=32,
)


@dataclass
class LlamaFlavor:
    num_layers: int
    num_heads: int
    num_kv_heads: int
    embed_dim: int
    intermediate_dim: int
    norm_eps: float = 1e-5
    rope_base: float = 500_000.0
    rope_scale_factor: float = 32.0
    max_seq_len: int = 2048


FLAVORS = {
    "llama-8B": LlamaFlavor(
        num_layers=32, num_heads=32, num_kv_heads=8,
        embed_dim=4096, intermediate_dim=14_336,
    ),
    "llama-300M": LlamaFlavor(
        num_layers=8, num_heads=24, num_kv_heads=6,
        embed_dim=1536, intermediate_dim=6912,
    ),
}


def llama3_scaled_freqs(
    head_dim: int,
    base: float,
    scale_factor: float,
    low_freq_factor: float = 1.0,
    high_freq_factor: float = 4.0,
    old_context_len: int = 8192,
) -> mx.array:
    """Llama 3.x piecewise-scaled RoPE frequencies for mx.fast.rope.

    mx.fast.rope expects inverse frequencies (angle = position / freq), the
    reciprocal of torchtune's theta, so the scaling multiplies where
    torchtune divides.
    """
    freqs = base ** (mx.arange(0, head_dim, 2, dtype=mx.float32) / head_dim)
    wavelens = 2 * math.pi * freqs
    low_freq_wavelen = old_context_len / low_freq_factor
    high_freq_wavelen = old_context_len / high_freq_factor
    smooth = (old_context_len / wavelens - low_freq_factor) / (
        high_freq_factor - low_freq_factor
    )
    smoothed = freqs / ((1 - smooth) / scale_factor + smooth)
    out = mx.where(wavelens > low_freq_wavelen, freqs * scale_factor, freqs)
    is_medium = (wavelens <= low_freq_wavelen) & (wavelens >= high_freq_wavelen)
    return mx.where(is_medium, smoothed, out)
