"""Spot-check torch vs MLX logit parity on the real 8B weights.

Phase 1 (torch): tokenize a fixed prompt, run one argmax frame, save logits.
Phase 2 (mlx):   run the same prompt teacher-forced, compare logits.

Run:
  MISO_TTS_TOKENIZER=unsloth/Llama-3.2-1B uv run python scripts/check_8b_parity.py torch
  MISO_TTS_TOKENIZER=unsloth/Llama-3.2-1B uv run python scripts/check_8b_parity.py mlx
"""
import os
import sys

os.environ.setdefault("NO_TORCH_COMPILE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np

TEXT = "Parity check sentence for the MLX port."
SPEAKER = 0
NPZ = "/tmp/miso_8b_parity.npz"


def phase_torch():
    import torch
    from generator import _load_model, load_llama3_tokenizer, tokenize_text_segment
    from models import MISO_TTS_8B_CONFIG

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = load_llama3_tokenizer()
    frame, mask = tokenize_text_segment(tok, TEXT, SPEAKER, 33, device)
    tokens = frame.unsqueeze(0)
    tokens_mask = mask.unsqueeze(0)
    pos = torch.arange(tokens.size(1), device=device).unsqueeze(0)

    model = _load_model("MisoLabs/MisoTTS", MISO_TTS_8B_CONFIG, device=device,
                        dtype=torch.bfloat16)
    model.setup_caches(1)

    logits_out, forced = [], []
    with torch.inference_mode():
        cm = model.backbone_causal_mask[pos, :]
        h = (model._embed_tokens(tokens) * tokens_mask.unsqueeze(-1)).sum(dim=2)
        h = model.backbone(h, input_pos=pos, mask=cm).to(dtype=torch.bfloat16)
        last_h = h[:, -1, :]
        c0_logits = model.codebook0_head(last_h)
        logits_out.append(c0_logits.float().cpu().numpy())
        c0 = c0_logits.argmax(dim=-1, keepdim=True)
        forced.append(int(c0))
        curr_h = torch.cat([last_h.unsqueeze(1), model._embed_audio(0, c0)], dim=1)
        curr_pos = torch.arange(0, 2, device=device).unsqueeze(0)
        model.decoder.reset_caches()
        for i in range(1, 32):
            dm = model.decoder_causal_mask[curr_pos, :]
            dh = model.decoder(model.projection(curr_h), input_pos=curr_pos, mask=dm
                               ).to(dtype=torch.bfloat16)
            ci_logits = torch.mm(dh[:, -1, :], model.audio_head[i - 1])
            logits_out.append(ci_logits.float().cpu().numpy())
            ci = ci_logits.argmax(dim=-1, keepdim=True)
            forced.append(int(ci))
            curr_h = model._embed_audio(i, ci)
            curr_pos = curr_pos[:, -1:] + 1

    np.savez(NPZ, prompt=tokens.cpu().numpy(), mask=tokens_mask.cpu().numpy(),
             logits=np.stack([l[0] for l in logits_out]), forced=np.array(forced))
    print(f"torch phase done -> {NPZ}")


def phase_mlx():
    import mlx.core as mx
    from miso_mlx.models import load_model

    data = np.load(NPZ)
    model = load_model("miso-tts-8b-mlx-bf16")

    tokens = mx.array(data["prompt"].astype(np.int32))
    # bf16, not fp32: an fp32 mask would upcast every activation after the
    # embedding product and the comparison would no longer match the bf16
    # torch reference (and run 2x slower).
    mask = mx.array(data["mask"]).astype(mx.bfloat16)
    forced = data["forced"]

    model.reset_caches()
    h = (model._embed_tokens(tokens) * mask[..., None]).sum(axis=2)
    h = model.backbone(h, model._backbone_caches, mask="causal")
    last_h = h[:, -1, :]
    logits = [model.codebook0_head(last_h)]
    c0 = mx.array([[int(forced[0])]], dtype=mx.int32)
    curr_h = mx.concatenate([last_h[:, None, :], model._embed_audio(0, c0)], axis=1)
    caches = model.new_decoder_caches()
    dmask = "causal"
    for i in range(1, 32):
        dh = model.decoder(model.projection(curr_h), caches, mask=dmask)
        logits.append(dh[:, -1, :] @ model.audio_head[i - 1])
        ci = mx.array([[int(forced[i])]], dtype=mx.int32)
        curr_h = model._embed_audio(i, ci)
        dmask = None

    ref = data["logits"]
    top1_match, cos_all = 0, []
    for i, l in enumerate(logits):
        a = np.array(l.astype(mx.float32))[0]
        b = ref[i]
        cos = float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
        cos_all.append(cos)
        top1 = int(a.argmax()) == int(b.argmax())
        top1_match += top1
        print(f"codebook {i:2d}: cosine={cos:.5f} top1_match={top1}")
    print(f"\nSUMMARY: top1 {top1_match}/32, min cosine {min(cos_all):.5f}")
    assert min(cos_all) > 0.98, "logit cosine too low - architecture mismatch"
    assert top1_match >= 30, "too many argmax mismatches for bf16 noise"
    print("8B PARITY OK")


if __name__ == "__main__":
    {"torch": phase_torch, "mlx": phase_mlx}[sys.argv[1]]()
