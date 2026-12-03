# AGENTS.md — Colab CLI Hub

This repository provides a zero-dependency client CLI (`colab`) and MCP Server (`colab-mcp`) for remote Google Colab GPUs authenticated via a Broker API Key.

- Read [`SKILL.md`](./SKILL.md) for the complete GPU execution workflow (`status` -> `new` -> `push` -> `run`/`exec` -> `pull` / `pull --direct` -> `stop`).
- **Hard Rules:**
  1. Never push or pull files `> 50 MB` through standard Broker inline endpoints; use direct Colab downloads (`gdown` / `huggingface_hub` / `colab pull --direct`).
  2. Never commit API keys, `~/.colab-hub/config.json`, OAuth JSON files, or `.env` files.
  3. Always save/pull artifacts BEFORE calling `colab stop`, and ALWAYS call `colab stop` when a job finishes.
  4. Never attempt to stop or interfere with sessions not belonging to your task.
