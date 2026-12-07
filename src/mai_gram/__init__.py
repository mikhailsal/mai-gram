"""mai-gram -- Lightweight Telegram-to-LLM bridge via OpenRouter."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("mai-gram")
except PackageNotFoundError:
    __version__ = "0+unknown"
