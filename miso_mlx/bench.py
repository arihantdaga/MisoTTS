"""Benchmark MLX MisoTTS steady-state generation. Mirrors the torch protocol:
keep the model loaded, discard one warmup run, average 3 timed runs."""

import os
import time

os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ["NO_TORCH_COMPILE"] = "1"
os.environ.setdefault("MISO_TTS_TOKENIZER", "unsloth/Llama-3.2-1B")

from miso_mlx.generator import load_miso_8b_mlx

N_RUNS = 3
MAX_MS = 5_000
TEXT = (
    "I'm just honestly not that into him, you know? And it's just like, "
    "I know I said I'd go out with you and stuff, but I really can't anymore."
)


def main():
    model_dir = os.environ.get("MISO_TTS_MLX_MODEL", "miso-tts-8b-mlx-q8")
    t0 = time.time()
    generator = load_miso_8b_mlx(model_dir, mimi_device="cpu")
    print(f"{model_dir} loaded in {time.time()-t0:.1f}s")

    def timed():
        t0 = time.time()
        audio = generator.generate(text=TEXT, speaker=0, context=[],
                                   max_audio_length_ms=MAX_MS)
        dt = time.time() - t0
        audio_s = audio.shape[0] / generator.sample_rate
        return dt, audio_s, round(audio_s * 1000 / 80)

    dt, audio_s, frames = timed()
    print(f"  warmup: {dt:.1f}s for {audio_s:.2f}s audio ({dt/frames*1000:.0f} ms/frame)")
    results = [timed() for _ in range(N_RUNS)]
    for i, (dt, audio_s, frames) in enumerate(results):
        print(f"  run {i+1}: {dt:.1f}s for {audio_s:.2f}s audio ({dt/frames*1000:.0f} ms/frame)")
    tot_dt = sum(r[0] for r in results)
    tot_audio = sum(r[1] for r in results)
    tot_frames = sum(r[2] for r in results)
    print(f"\nAVG: {tot_dt/N_RUNS:.1f}s/run | {tot_dt/tot_frames*1000:.0f} ms/frame | "
          f"RTF {tot_dt/tot_audio:.2f}x")


if __name__ == "__main__":
    main()
