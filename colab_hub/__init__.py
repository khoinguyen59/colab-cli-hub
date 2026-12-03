"""Colab CLI Hub — Client CLI & MCP Server for remote Google Colab GPUs via Broker API Key."""

__version__ = "1.0.0"

from colab_hub.client import ColabHubClient, ColabHubError

__all__ = ["ColabHubClient", "ColabHubError", "__version__"]
