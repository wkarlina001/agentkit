"""Build a provider from a model profile. Adapters are imported lazily so that
the `anthropic` SDK is only loaded when an Anthropic profile is selected."""

from __future__ import annotations

from ..config import ConfigError, ModelProfile
from .base import Provider


def make_provider(profile: ModelProfile) -> Provider:
    if profile.provider == "anthropic":
        from .anthropic import AnthropicProvider

        return AnthropicProvider(profile)
    if profile.provider == "openai_compat":
        from .openai_compat import OpenAICompatProvider

        return OpenAICompatProvider(profile)
    raise ConfigError(
        f"profile '{profile.name}': unknown provider '{profile.provider}' "
        "(expected 'anthropic' or 'openai_compat')"
    )
