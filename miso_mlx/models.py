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


class KVCache:
    """Concatenation KV cache. Positions are always contiguous in this model
    (prompt arange, then +1 per frame; decoder restarts at 0 each frame), so
    `offset` fully replaces the torch implementation's explicit input_pos."""

    def __init__(self):
        self.k = None
        self.v = None

    @property
    def offset(self) -> int:
        return 0 if self.k is None else self.k.shape[2]

    def update(self, k: mx.array, v: mx.array):
        if self.k is None:
            self.k, self.v = k, v
        else:
            self.k = mx.concatenate([self.k, k], axis=2)
            self.v = mx.concatenate([self.v, v], axis=2)
        return self.k, self.v


class Attention(nn.Module):
    def __init__(self, cfg: LlamaFlavor):
        super().__init__()
        self.n_heads = cfg.num_heads
        self.n_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.embed_dim // cfg.num_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(cfg.embed_dim, cfg.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.embed_dim, cfg.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.embed_dim, cfg.num_kv_heads * self.head_dim, bias=False)
        self.output_proj = nn.Linear(cfg.num_heads * self.head_dim, cfg.embed_dim, bias=False)
        # Leading underscore keeps this out of parameters()/quantization.
        self._freqs = llama3_scaled_freqs(
            self.head_dim, base=cfg.rope_base, scale_factor=cfg.rope_scale_factor
        )

    def __call__(self, x: mx.array, cache: KVCache, mask=None) -> mx.array:
        B, L, _ = x.shape
        q = self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        # torchtune rotates interleaved (even, odd) pairs -> traditional=True.
        q = mx.fast.rope(q, self.head_dim, traditional=True, base=None,
                         scale=1.0, offset=cache.offset, freqs=self._freqs)
        k = mx.fast.rope(k, self.head_dim, traditional=True, base=None,
                         scale=1.0, offset=cache.offset, freqs=self._freqs)
        k, v = cache.update(k, v)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return self.output_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))


class MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.w2(nn.silu(self.w1(x)) * self.w3(x))


class TransformerLayer(nn.Module):
    def __init__(self, cfg: LlamaFlavor):
        super().__init__()
        self.attn = Attention(cfg)
        self.mlp = MLP(cfg.embed_dim, cfg.intermediate_dim)
        self.sa_norm = nn.RMSNorm(cfg.embed_dim, eps=cfg.norm_eps)
        self.mlp_norm = nn.RMSNorm(cfg.embed_dim, eps=cfg.norm_eps)

    def __call__(self, x: mx.array, cache: KVCache, mask=None) -> mx.array:
        x = x + self.attn(self.sa_norm(x), cache, mask)
        return x + self.mlp(self.mlp_norm(x))


class LlamaTransformer(nn.Module):
    def __init__(self, cfg: LlamaFlavor):
        super().__init__()
        self.cfg = cfg
        self.layers = [TransformerLayer(cfg) for _ in range(cfg.num_layers)]
        self.norm = nn.RMSNorm(cfg.embed_dim, eps=cfg.norm_eps)

    def __call__(self, x: mx.array, caches, mask=None) -> mx.array:
        for layer, cache in zip(self.layers, caches):
            x = layer(x, cache, mask)
        return self.norm(x)


def sample_topk(logits: mx.array, topk: int, temperature: float) -> mx.array:
    """Top-k sampling. Returns (B, 1) int32. topk=1 degenerates to argmax."""
    logits = logits / temperature
    idx = mx.argpartition(-logits, kth=topk - 1, axis=-1)[..., :topk]
    top_logits = mx.take_along_axis(logits, idx, axis=-1)
    choice = mx.random.categorical(top_logits)
    return mx.take_along_axis(idx, choice[..., None], axis=-1).astype(mx.int32)


class Model(nn.Module):
    def __init__(self, config: ModelArgs):
        super().__init__()
        self.config = config
        self.backbone_cfg = FLAVORS[config.backbone_flavor]
        self.decoder_cfg = FLAVORS[config.decoder_flavor]
        self.backbone = LlamaTransformer(self.backbone_cfg)
        self.decoder = LlamaTransformer(self.decoder_cfg)
        self.text_embeddings = nn.Embedding(config.text_vocab_size, self.backbone_cfg.embed_dim)
        self.audio_embeddings = nn.Embedding(
            config.audio_vocab_size * config.audio_num_codebooks, self.backbone_cfg.embed_dim
        )
        self.projection = nn.Linear(self.backbone_cfg.embed_dim, self.decoder_cfg.embed_dim, bias=False)
        self.codebook0_head = nn.Linear(self.backbone_cfg.embed_dim, config.audio_vocab_size, bias=False)
        self.audio_head = mx.zeros(
            (config.audio_num_codebooks - 1, self.decoder_cfg.embed_dim, config.audio_vocab_size)
        )
        self.reset_caches()

    def reset_caches(self):
        self._backbone_caches = [KVCache() for _ in range(self.backbone_cfg.num_layers)]

    def new_decoder_caches(self):
        return [KVCache() for _ in range(self.decoder_cfg.num_layers)]

    def _embed_audio(self, codebook: int, tokens: mx.array) -> mx.array:
        return self.audio_embeddings(tokens + codebook * self.config.audio_vocab_size)

    def _embed_tokens(self, tokens: mx.array) -> mx.array:
        # tokens: (B, S, audio_num_codebooks + 1) int32
        text = self.text_embeddings(tokens[..., -1:])  # (B, S, 1, D)
        audio_tokens = tokens[..., :-1] + self.config.audio_vocab_size * mx.arange(
            self.config.audio_num_codebooks
        )
        audio = self.audio_embeddings(audio_tokens)  # (B, S, K, D)
        return mx.concatenate([audio, text], axis=2)

    def generate_frame(self, tokens: mx.array, tokens_mask: mx.array,
                       temperature: float, topk: int) -> mx.array:
        """tokens: (B, S, K+1) int32 continuing from the backbone cache.
        Returns (B, K) int32 sampled codebook tokens."""
        embeds = self._embed_tokens(tokens)
        h = (embeds * tokens_mask.astype(embeds.dtype)[..., None]).sum(axis=2)
        mask = "causal" if tokens.shape[1] > 1 else None
        h = self.backbone(h, self._backbone_caches, mask=mask)

        last_h = h[:, -1, :]
        c0 = sample_topk(self.codebook0_head(last_h), topk, temperature)
        curr_h = mx.concatenate([last_h[:, None, :], self._embed_audio(0, c0)], axis=1)
        samples = [c0]

        caches = self.new_decoder_caches()
        dmask = "causal"
        for i in range(1, self.config.audio_num_codebooks):
            dh = self.decoder(self.projection(curr_h), caches, mask=dmask)
            ci = sample_topk(dh[:, -1, :] @ self.audio_head[i - 1], topk, temperature)
            samples.append(ci)
            curr_h = self._embed_audio(i, ci)
            dmask = None

        frame = mx.concatenate(samples, axis=1)
        mx.eval(frame)
        return frame


def load_model(path: str) -> Model:
    """Load a converted MLX model directory (model.safetensors + config.json)."""
    with open(os.path.join(path, "config.json")) as f:
        cfg = json.load(f)
    quantization = cfg.pop("quantization", None)
    model = Model(ModelArgs(**cfg))
    if quantization:
        nn.quantize(model, **quantization)
    model.load_weights(os.path.join(path, "model.safetensors"), strict=True)
    mx.eval(model.parameters())
    model.eval()
    return model
