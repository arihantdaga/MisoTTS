"""Provider registry. Add new engines here.

Select the active provider with the TTS_PROVIDER env var (default: misotts).
"""

from .base import ModelInfo, TTSProvider, VoiceInfo

REGISTRY = {}


def register(name: str, factory) -> None:
    REGISTRY[name] = factory


def get_provider(name: str) -> TTSProvider:
    if name not in REGISTRY:
        raise KeyError(f"Unknown provider {name!r}; available: {sorted(REGISTRY)}")
    return REGISTRY[name]()


def _register_builtins():
    from .misotts import MisoTTSMLXProvider

    register("misotts", MisoTTSMLXProvider)


_register_builtins()

__all__ = ["ModelInfo", "TTSProvider", "VoiceInfo", "REGISTRY", "get_provider", "register"]
