#!/usr/bin/env python3
"""Scan repository files to ensure ZERO secrets, VPS IPs, OAuth tokens, or personal paths leak before git push."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PATTERNS = [
    ("Real Broker API Key", re.compile(r"ck_live_[A-Za-z0-9_-]{20,}")),
    ("Google OAuth Refresh Token", re.compile(r"1//[0-9A-Za-z_-]{30,}")),
    ("Google OAuth Client Secret", re.compile(r"GOCSPX-[0-9A-Za-z_-]{15,}")),
    ("Private Key Header", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("Telegram Bot Token", re.compile(r"\b\d{8,11}:AA[0-9A-Za-z_-]{30,}\b")),
    ("Oracle Cloud OCID", re.compile(r"ocid1\.[a-z]+\.oc1\.")),
    ("Public VPS IPv4 (149.118.* / 140.245.*)", re.compile(r"\b(?:149\.118|140\.245)\.\d+\.\d+\b")),
    ("Personal Windows Path", re.compile(r"Nguyen Trong Khoi", re.IGNORECASE)),
    ("Personal Gmail Address", re.compile(r"[a-zA-Z0-9._%+-]+@gmail\.com")),
    ("TryCloudflare Active Tunnel URL", re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")),
    ("Forbidden Long Dash (use '-' instead)", re.compile(r"[\u2013\u2014]")),
]

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "dist", "build", ".venv", "venv"}
SKIP_FILES = {"check_secrets.py"}


def main() -> int:
    findings: list[str] = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.name in SKIP_FILES:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for label, rx in PATTERNS:
            for match in rx.finditer(text):
                snippet = match.group(0)[:40]
                if "xxxx" in snippet or "replace_with" in snippet:
                    continue
                findings.append(f"{path.relative_to(ROOT)}: [{label}] {snippet}")

    if findings:
        print("SECRET SCAN FAILED! Found potential sensitive values:")
        for item in findings:
            print("  -", item)
        return 1

    print("SECRET SCAN PASSED: 0 sensitive leaks detected.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
