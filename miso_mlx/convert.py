"""Convert the torchtune-format MisoTTS checkpoint to MLX weights."""

import mlx.core as mx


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
