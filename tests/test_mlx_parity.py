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


TINY = dict(num_layers=2, num_heads=4, num_kv_heads=2, embed_dim=64,
            intermediate_dim=128)


def _build_tiny_pair(tmp_path):
    """Returns (torch_model, mlx_model, config) with identical fp32 weights."""
    import models as torch_models
    from torchtune.models import llama3_2

    import miso_mlx.models as mlx_models
    from miso_mlx.convert import convert_weights

    def tiny_torch():
        return llama3_2.llama3_2(
            vocab_size=128_256, num_layers=TINY["num_layers"],
            num_heads=TINY["num_heads"], num_kv_heads=TINY["num_kv_heads"],
            embed_dim=TINY["embed_dim"], max_seq_len=64,
            intermediate_dim=TINY["intermediate_dim"], attn_dropout=0.0,
            norm_eps=1e-5, rope_base=500_000, scale_factor=32,
        )

    torch_models.FLAVORS["llama-tiny"] = tiny_torch
    mlx_models.FLAVORS["llama-tiny"] = mlx_models.LlamaFlavor(
        max_seq_len=64, **TINY
    )

    config = torch_models.ModelArgs(
        backbone_flavor="llama-tiny", decoder_flavor="llama-tiny",
        text_vocab_size=512, audio_vocab_size=67, audio_num_codebooks=4,
    )
    torch.manual_seed(0)
    tm = torch_models.Model(config)
    tm.audio_head.data.normal_(0, 0.02)  # nn.Parameter(torch.empty) is uninitialized
    tm.eval()

    from safetensors.torch import save_file
    ckpt = tmp_path / "model.safetensors"
    save_file(tm.state_dict(), str(ckpt))

    mlx_config = mlx_models.ModelArgs(**{
        f: getattr(config, f) for f in (
            "backbone_flavor", "decoder_flavor", "text_vocab_size",
            "audio_vocab_size", "audio_num_codebooks",
        )
    })
    mm = mlx_models.Model(mlx_config)
    mm.load_weights(list(convert_weights(mx.load(str(ckpt))).items()))
    mx.eval(mm.parameters())

    tm.setup_caches(1)
    return tm, mm, config


def _random_prompt(config, seq=6, seed=1):
    rng = np.random.default_rng(seed)
    fs = config.audio_num_codebooks + 1
    tokens = np.zeros((1, seq, fs), dtype=np.int64)
    tokens[0, :, -1] = rng.integers(0, config.text_vocab_size, seq)
    mask = np.zeros((1, seq, fs), dtype=bool)
    mask[0, :, -1] = True
    return tokens, mask


def models_index_mask(mask, input_pos):
    return mask[input_pos, :]


def _torch_frame_logits(tm, tokens, mask):
    """Mirror of Model.generate_frame that records logits and argmax-forces
    each codebook token. Returns (all_logits, frame)."""
    t = torch.from_numpy(tokens)
    m = torch.from_numpy(mask)
    pos = torch.arange(t.size(1)).unsqueeze(0)
    tm.reset_caches()
    with torch.inference_mode():
        cm = models_index_mask(tm.backbone_causal_mask, pos)
        h = (tm._embed_tokens(t) * m.unsqueeze(-1)).sum(dim=2)
        h = tm.backbone(h, input_pos=pos, mask=cm).to(dtype=h.dtype)
        last_h = h[:, -1, :]
        logits = [tm.codebook0_head(last_h)]
        c0 = logits[-1].argmax(dim=-1, keepdim=True)
        curr_h = torch.cat([last_h.unsqueeze(1), tm._embed_audio(0, c0)], dim=1)
        sample = c0
        curr_pos = torch.arange(0, curr_h.size(1)).unsqueeze(0)
        tm.decoder.reset_caches()
        for i in range(1, tm.config.audio_num_codebooks):
            dm = models_index_mask(tm.decoder_causal_mask, curr_pos)
            dh = tm.decoder(tm.projection(curr_h), input_pos=curr_pos, mask=dm)
            ci_logits = torch.mm(dh[:, -1, :], tm.audio_head[i - 1])
            logits.append(ci_logits)
            ci = ci_logits.argmax(dim=-1, keepdim=True)
            sample = torch.cat([sample, ci], dim=1)
            curr_h = tm._embed_audio(i, ci)
            curr_pos = curr_pos[:, -1:] + 1
    return [l.float().numpy() for l in logits], sample.numpy()


def _mlx_frame_logits(mm, tokens, mask, forced):
    """Same recording on the MLX side, forcing the torch argmax tokens so
    both sides always see identical inputs."""
    t = mx.array(tokens.astype(np.int32))
    m = mx.array(mask).astype(mx.float32)
    mm.reset_caches()
    h = (mm._embed_tokens(t) * m[..., None]).sum(axis=2)
    h = mm.backbone(h, mm._backbone_caches, mask="causal")
    last_h = h[:, -1, :]
    logits = [mm.codebook0_head(last_h)]
    c0 = mx.array(forced[:, 0:1].astype(np.int32))
    curr_h = mx.concatenate([last_h[:, None, :], mm._embed_audio(0, c0)], axis=1)
    caches = mm.new_decoder_caches()
    dmask = "causal"
    for i in range(1, mm.config.audio_num_codebooks):
        dh = mm.decoder(mm.projection(curr_h), caches, mask=dmask)
        logits.append(dh[:, -1, :] @ mm.audio_head[i - 1])
        ci = mx.array(forced[:, i:i + 1].astype(np.int32))
        curr_h = mm._embed_audio(i, ci)
        dmask = None
    return [np.array(l.astype(mx.float32)) for l in logits]


def test_backbone_hidden_state_parity(tmp_path):
    tm, mm, config = _build_tiny_pair(tmp_path)
    tokens, mask = _random_prompt(config)
    pos = torch.arange(tokens.shape[1]).unsqueeze(0)
    with torch.inference_mode():
        tm.reset_caches()
        cm = models_index_mask(tm.backbone_causal_mask, pos)
        th = (tm._embed_tokens(torch.from_numpy(tokens)) *
              torch.from_numpy(mask).unsqueeze(-1)).sum(dim=2)
        th = tm.backbone(th, input_pos=pos, mask=cm)
    mm.reset_caches()
    t = mx.array(tokens.astype(np.int32))
    m = mx.array(mask).astype(mx.float32)
    mh = (mm._embed_tokens(t) * m[..., None]).sum(axis=2)
    mh = mm.backbone(mh, mm._backbone_caches, mask="causal")
    np.testing.assert_allclose(
        np.array(mh), th.float().numpy(), rtol=1e-3, atol=1e-4
    )


def test_full_frame_logit_parity(tmp_path):
    tm, mm, config = _build_tiny_pair(tmp_path)
    tokens, mask = _random_prompt(config)
    torch_logits, frame = _torch_frame_logits(tm, tokens, mask)
    mlx_logits = _mlx_frame_logits(mm, tokens, mask, frame)
    assert len(mlx_logits) == config.audio_num_codebooks
    for i, (a, b) in enumerate(zip(mlx_logits, torch_logits)):
        np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-3,
                                   err_msg=f"codebook {i}")
        assert a.argmax() == b.argmax(), f"argmax mismatch at codebook {i}"


def test_convert_roundtrip_unquantized(tmp_path):
    from miso_mlx.convert import convert_checkpoint
    from miso_mlx.models import load_model

    tm, mm, config = _build_tiny_pair(tmp_path)
    out_dir = tmp_path / "mlx-tiny"
    convert_checkpoint(
        str(tmp_path / "model.safetensors"),
        backbone_flavor=config.backbone_flavor,
        decoder_flavor=config.decoder_flavor,
        text_vocab_size=config.text_vocab_size,
        audio_vocab_size=config.audio_vocab_size,
        audio_num_codebooks=config.audio_num_codebooks,
        out_dir=str(out_dir), bits=None,
    )
    loaded = load_model(str(out_dir))
    tokens, mask = _random_prompt(config)
    _, frame = _torch_frame_logits(tm, tokens, mask)
    got = _mlx_frame_logits(loaded, tokens, mask, frame)
    want = _mlx_frame_logits(mm, tokens, mask, frame)
    for a, b in zip(got, want):
        np.testing.assert_allclose(a, b, rtol=0, atol=0)  # identical weights


def test_convert_roundtrip_quantized(tmp_path):
    from miso_mlx.convert import convert_checkpoint
    from miso_mlx.models import load_model

    tm, mm, config = _build_tiny_pair(tmp_path)
    out_dir = tmp_path / "mlx-tiny-q8"
    convert_checkpoint(
        str(tmp_path / "model.safetensors"),
        backbone_flavor=config.backbone_flavor,
        decoder_flavor=config.decoder_flavor,
        text_vocab_size=config.text_vocab_size,
        audio_vocab_size=config.audio_vocab_size,
        audio_num_codebooks=config.audio_num_codebooks,
        out_dir=str(out_dir), bits=8,
    )
    loaded = load_model(str(out_dir))
    tokens, mask = _random_prompt(config)
    logits, frame = _torch_frame_logits(tm, tokens, mask)
    got = _mlx_frame_logits(loaded, tokens, mask, frame)
    # 8-bit should track fp32 closely: cosine similarity per codebook row.
    for i, (a, b) in enumerate(zip(got, logits)):
        cos = float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
        assert cos > 0.99, f"codebook {i}: cosine {cos}"


def test_sample_topk_top1_is_argmax():
    from miso_mlx.models import sample_topk
    logits = mx.array(np.random.default_rng(2).normal(size=(1, 67)).astype(np.float32))
    tok = sample_topk(logits, topk=1, temperature=0.9)
    assert int(tok[0, 0]) == int(np.array(logits).argmax())
