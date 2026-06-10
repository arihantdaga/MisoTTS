"""Convert the torchtune-format MisoTTS checkpoint to MLX weights."""

import argparse
import json
import os
from dataclasses import asdict

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from .models import MISO_TTS_8B_CONFIG, Model, ModelArgs


def convert_weights(weights: dict) -> dict:
    """Rename torchtune keys to MLX module paths.

    The module trees are name-identical by construction; the only difference
    is that torchtune calls the RMSNorm parameter `.scale` while mlx.nn calls
    it `.weight`.
    """
    out = {}
    for key, value in weights.items():
        if key.endswith("norm.scale"):
            key = key[: -len("scale")] + "weight"
        out[key] = value
    return out


def convert_checkpoint(
    checkpoint_path: str,
    out_dir: str,
    backbone_flavor: str,
    decoder_flavor: str,
    text_vocab_size: int,
    audio_vocab_size: int,
    audio_num_codebooks: int,
    bits: int | None = 8,
    group_size: int = 64,
    dtype: str | None = None,
) -> str:
    config = ModelArgs(
        backbone_flavor=backbone_flavor,
        decoder_flavor=decoder_flavor,
        text_vocab_size=text_vocab_size,
        audio_vocab_size=audio_vocab_size,
        audio_num_codebooks=audio_num_codebooks,
    )
    weights = convert_weights(mx.load(checkpoint_path))
    if dtype is not None:
        # The published checkpoint stores fp32; the torch loader casts to
        # bf16 at load time (generator._load_model), so match it here.
        target = getattr(mx, dtype)
        weights = {k: v.astype(target) for k, v in weights.items()}
    model = Model(config)
    model.load_weights(list(weights.items()))

    quantization = None
    if bits is not None:
        # Quantizes every nn.Linear and nn.Embedding (all dims divisible by
        # group_size in this model). audio_head is a raw parameter -> untouched.
        nn.quantize(model, group_size=group_size, bits=bits)
        quantization = {"group_size": group_size, "bits": bits}

    mx.eval(model.parameters())
    os.makedirs(out_dir, exist_ok=True)
    mx.save_safetensors(
        os.path.join(out_dir, "model.safetensors"),
        dict(tree_flatten(model.parameters())),
    )
    cfg = asdict(config)
    cfg["quantization"] = quantization
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    return out_dir


def main():
    parser = argparse.ArgumentParser(description="Convert MisoTTS to MLX")
    parser.add_argument("--source", default="MisoLabs/MisoTTS",
                        help="HF repo id, or path to model.safetensors")
    parser.add_argument("--bits", type=int, default=8, choices=[4, 8],
                        help="quantization bits; pass --no-quantize for bf16")
    parser.add_argument("--no-quantize", action="store_true")
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--dtype", default="bfloat16",
                        help="cast weights before quantization/saving "
                             "(the published checkpoint stores fp32)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if os.path.isfile(args.source):
        checkpoint = args.source
    else:
        from huggingface_hub import hf_hub_download
        checkpoint = hf_hub_download(repo_id=args.source, filename="model.safetensors")

    bits = None if args.no_quantize else args.bits
    tag = "bf16" if bits is None else f"q{bits}"
    out_dir = args.out or f"miso-tts-8b-mlx-{tag}"
    convert_checkpoint(checkpoint, out_dir, bits=bits,
                       group_size=args.group_size, dtype=args.dtype,
                       **asdict(MISO_TTS_8B_CONFIG))
    print(f"Converted -> {out_dir}")


if __name__ == "__main__":
    main()
