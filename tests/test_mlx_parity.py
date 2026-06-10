import mlx.core as mx
import numpy as np
import torch


def test_rope_parity_against_torchtune():
    """mx.fast.rope(traditional=True) with our scaled freqs must match
    torchtune's Llama3ScaledRoPE (interleaved-pair rotation) exactly."""
    from torchtune.models.llama3_1._position_embeddings import Llama3ScaledRoPE

    from miso_mlx.models import llama3_scaled_freqs

    head_dim, n_heads, seq, offset = 64, 4, 7, 5
    base, scale_factor = 500_000, 32

    tt_rope = Llama3ScaledRoPE(
        dim=head_dim, max_seq_len=64, base=base, scale_factor=scale_factor
    )
    x = torch.randn(1, seq, n_heads, head_dim)  # torchtune layout (B, S, H, D)
    input_pos = torch.arange(offset, offset + seq).unsqueeze(0)
    expected = tt_rope(x, input_pos=input_pos)  # (B, S, H, D)

    freqs = llama3_scaled_freqs(head_dim, base=base, scale_factor=scale_factor)
    x_mlx = mx.array(x.numpy()).transpose(0, 2, 1, 3)  # MLX layout (B, H, S, D)
    out = mx.fast.rope(
        x_mlx, head_dim, traditional=True, base=None, scale=1.0,
        offset=offset, freqs=freqs,
    )
    out = np.array(out.transpose(0, 2, 1, 3))

    np.testing.assert_allclose(out, expected.numpy(), rtol=1e-4, atol=1e-4)
