"""Provider interface for the TTS demo.

The web app only talks to this interface. To add a new engine (e.g. Sesame
CSM, an HTTP API, a different local model), implement TTSProvider and
register it in demo.providers.REGISTRY.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class ModelInfo:
    id: str
    name: str
    description: str = ""


@dataclass
class VoiceInfo:
    id: str
    name: str
    description: str = ""


class TTSProvider(ABC):
    """A text-to-speech engine exposing models and voices."""

    name: str

    @abstractmethod
    def list_models(self) -> list[ModelInfo]:
        """Models currently available to this provider."""

    @abstractmethod
    def list_voices(self, model_id: str) -> list[VoiceInfo]:
        """Voices available for the given model."""

    @abstractmethod
    def synthesize(
        self,
        text: str,
        model_id: str,
        voice_id: str,
        max_seconds: float = 15.0,
    ) -> tuple[int, np.ndarray]:
        """Generate speech. Returns (sample_rate, mono float32 samples)."""
