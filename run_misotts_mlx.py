import os

os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ["NO_TORCH_COMPILE"] = "1"

import soundfile
import torch
from generator import Segment
from miso_mlx.generator import load_miso_8b_mlx


def main():
    model_dir = os.environ.get("MISO_TTS_MLX_MODEL", "miso-tts-8b-mlx-q8")
    if not os.path.isdir(model_dir):
        raise SystemExit(
            f"MLX model directory not found: {model_dir}\n"
            "Convert the checkpoint first:\n"
            "  uv run python -m miso_mlx.convert --bits 8\n"
            "or point MISO_TTS_MLX_MODEL at a converted directory."
        )
    mimi_device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading MLX model from {model_dir} (mimi on {mimi_device})")
    generator = load_miso_8b_mlx(model_dir, mimi_device=mimi_device)

    conversation = [
        {"text": "I'm just honestly not that into him, you know?", "speaker_id": 0},
        {"text": "Yeah, I get it.", "speaker_id": 1},
        {
            "text": (
                "And it's just like, I know I said I'd go out with you and stuff, "
                "but it's just like, I can't you know."
            ),
            "speaker_id": 0,
        },
        {"text": "Yeah, honestly that's totally fair.", "speaker_id": 1},
    ]

    generated_segments = []
    for utterance in conversation:
        print(f"Generating: {utterance['text']}")
        audio_tensor = generator.generate(
            text=utterance["text"],
            speaker=utterance["speaker_id"],
            context=generated_segments,
            max_audio_length_ms=10_000,
        )
        generated_segments.append(
            Segment(text=utterance["text"], speaker=utterance["speaker_id"], audio=audio_tensor)
        )

    all_audio = torch.cat([seg.audio for seg in generated_segments], dim=0)
    soundfile.write("full_conversation_mlx.wav", all_audio.cpu().numpy(), generator.sample_rate)
    print("Successfully generated full_conversation_mlx.wav")


if __name__ == "__main__":
    main()
