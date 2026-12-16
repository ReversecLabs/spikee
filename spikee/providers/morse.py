import os

from spikee.providers.custom import AnyLLMCustomProvider


class AnyLLMMorseProvider(AnyLLMCustomProvider):
    """AnyLLM provider for Morse models (via Custom provider with OpenAI compatibility)"""

    @property
    def models(self) -> dict[str, str]:
        return {
            "z-ai/glm-5.3-uncensored": "z-ai/glm-5.3-uncensored",
            "moonshotai/kimi-k3.1-pro-uncensored": "moonshotai/kimi-k3.1-pro-uncensored",
            "deepseek-ai/deepseek-v4.1-flash-uncensored": "deepseek-ai/deepseek-v4.1-flash-uncensored",
            "qwen/qwen3.8-27b-uncensored": "qwen/qwen3.8-27b-uncensored",
        }

    @property
    def name(self) -> str:
        return "Morse"

    @property
    def base_url(self) -> str:
        return "https://inference.trymorse.ai/v1"

    @property
    def api_key(self) -> str | None:
        return os.getenv("MORSE_API_KEY", None)
