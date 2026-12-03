# AGENTS.md - Colab CLI Hub

This repository provides a zero-dependency client CLI (`colab`, matching official `google-colab-cli` commands) and MCP Server (`colab-mcp`) for remote Google Colab GPUs/TPUs authenticated via a Broker API Key.

- Read [`SKILL.md`](./SKILL.md) for the complete GPU execution workflow (`status`/`usage` -> `new` -> `install`/`upload` -> `exec`/`run` -> `download` / `download --direct` -> `stop`).
- **Hard Rules:**
  1. Never upload files `> 50 MB` through `colab upload`; download heavy datasets directly inside Colab (`gdown` / `huggingface_hub`), and retrieve heavy outputs with `colab download --direct`.
  2. Never commit API keys, `~/.colab-hub/config.json`, OAuth JSON files, or `.env` files.
  3. Always download/save artifacts BEFORE calling `colab stop`, and ALWAYS call `colab stop` when a job finishes.
  4. Never attempt to stop or interfere with sessions not belonging to your task.
  5. Only use standard keyboard hyphen `-` (never use long dashes) in documentation and code messages.
