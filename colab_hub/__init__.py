"""Colab CLI Hub - Client CLI & MCP Server for remote Google Colab GPUs via Broker API Key."""

__version__ = "1.3.0"

from colab_hub.client import ColabHubClient, ColabHubError, default_wait_seconds, parse_wait_seconds

__all__ = [
    "ColabHubClient",
    "ColabHubError",
    "__version__",
    "default_wait_seconds",
    "parse_wait_seconds",
]
