"""Zero-dependency HTTPS client for Colab CLI Hub Broker."""

from __future__ import annotations

import base64
import json
import os
import stat
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

CONFIG_DIR = Path.home() / ".colab-hub"
CONFIG_FILE = CONFIG_DIR / "config.json"
MAX_INLINE_BYTES = 50 * 1024 * 1024  # 50 MB via Broker proxy


class ColabHubError(Exception):
    def __init__(self, message: str, status_code: int = 0):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def load_saved_config() -> dict[str, str]:
    if not CONFIG_FILE.exists():
        return {}
    try:
        data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {
                "url": str(data.get("url") or "").strip().rstrip("/"),
                "key": str(data.get("key") or "").strip(),
            }
    except Exception:
        pass
    return {}


def save_config(url: str, key: str) -> Path:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"url": url.strip().rstrip("/"), "key": key.strip()}
    CONFIG_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    try:
        os.chmod(CONFIG_FILE, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass
    return CONFIG_FILE


def clear_config() -> bool:
    if CONFIG_FILE.exists():
        CONFIG_FILE.unlink()
        return True
    return False


class ColabHubClient:
    """Client speaking HTTPS + Bearer API Key to a Colab GPU Broker."""

    def __init__(self, base_url: str | None = None, api_key: str | None = None) -> None:
        saved = load_saved_config()
        resolved_url = (base_url or os.environ.get("COLAB_HUB_URL") or saved.get("url") or "").strip().rstrip("/")
        resolved_key = (api_key or os.environ.get("COLAB_HUB_KEY") or saved.get("key") or "").strip()

        if not resolved_url:
            raise ColabHubError(
                "Chưa cấu hình URL Broker. Hãy chạy: colab login --url <URL> --key <API_KEY> "
                "(hoặc đặt biến môi trường COLAB_HUB_URL và COLAB_HUB_KEY)."
            )
        if not resolved_key:
            raise ColabHubError(
                "Chưa cấu hình API Key. Hãy chạy: colab login --url <URL> --key <API_KEY> "
                "(hoặc đặt biến môi trường COLAB_HUB_KEY)."
            )
        self.base_url = resolved_url
        self.api_key = resolved_key

    def _headers(self, content_type: str | None = "application/json") -> dict[str, str]:
        hdr = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
            "User-Agent": "colab-cli-hub/1.0.0",
        }
        if content_type:
            hdr["Content-Type"] = content_type
        return hdr

    def _request_json(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        timeout: int = 120,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            headers=self._headers("application/json" if data is not None else None),
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            detail = err_body[:400]
            try:
                parsed = json.loads(err_body)
                if isinstance(parsed, dict) and parsed.get("detail"):
                    detail = str(parsed["detail"])
            except Exception:
                pass
            raise ColabHubError(f"HTTP {exc.code}: {detail}", status_code=exc.code) from exc
        except urllib.error.URLError as exc:
            raise ColabHubError(f"Không kết nối được tới Broker ({self.base_url}): {exc.reason}") from exc

    # -------------------- Core API Methods --------------------

    def me(self) -> dict[str, Any]:
        return self._request_json("GET", "/v1/me", timeout=30)

    def list_sessions(self, *, include_stopped: bool = False) -> list[dict[str, Any]]:
        qs = "?all=true" if include_stopped else ""
        res = self._request_json("GET", f"/v1/sessions{qs}", timeout=30)
        return list(res.get("sessions") or [])

    def create_session(
        self,
        *,
        session_name: str | None = None,
        gpu: str = "T4",
        high_mem: bool = False,
        wait_seconds: int = 125,
    ) -> dict[str, Any]:
        # Allow generous HTTP read timeout because priority fallback across accounts can take >2 min
        http_timeout = max(180, int(wait_seconds) * 3 + 30)
        res = self._request_json(
            "POST",
            "/v1/sessions",
            {
                "session_name": session_name,
                "gpu": gpu.upper(),
                "high_mem": bool(high_mem),
                "wait_seconds": int(wait_seconds),
            },
            timeout=http_timeout,
        )
        return res.get("session") or res

    def exec(
        self,
        session_ref: str,
        code: str,
        *,
        shell: bool = False,
        timeout: int = 300,
    ) -> dict[str, Any]:
        qref = urllib.parse.quote(session_ref, safe="")
        return self._request_json(
            "POST",
            f"/v1/sessions/{qref}/exec",
            {"code": code, "shell": bool(shell), "timeout": int(timeout)},
            timeout=int(timeout) + 60,
        )

    def push_file(self, session_ref: str, local_path: str | Path, remote_path: str) -> dict[str, Any]:
        lp = Path(local_path)
        if not lp.is_file():
            raise ColabHubError(f"Không tìm thấy file cục bộ: '{lp}'")
        size = lp.stat().st_size
        if size > MAX_INLINE_BYTES:
            raise ColabHubError(
                f"File '{lp.name}' nặng {size / 1024 / 1024:.1f} MB (> 50 MB). "
                "Không nên đẩy file lớn qua Broker — hãy tải trực tiếp trên Colab bằng gdown (Google Drive) hoặc huggingface-cli."
            )
        raw = lp.read_bytes()
        qref = urllib.parse.quote(session_ref, safe="")
        return self._request_json(
            "POST",
            f"/v1/sessions/{qref}/push",
            {
                "remote_path": remote_path,
                "content_base64": base64.b64encode(raw).decode("ascii"),
            },
            timeout=180,
        )

    def pull_file(self, session_ref: str, remote_path: str, local_path: str | Path | None = None) -> dict[str, Any]:
        qref = urllib.parse.quote(session_ref, safe="")
        qs = urllib.parse.urlencode({"remote_path": remote_path})
        url = f"{self.base_url}/v1/sessions/{qref}/pull?{qs}"
        req = urllib.request.Request(url, headers=self._headers(None), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            detail = err_body[:400]
            try:
                parsed = json.loads(err_body)
                if isinstance(parsed, dict) and parsed.get("detail"):
                    detail = str(parsed["detail"])
            except Exception:
                pass
            raise ColabHubError(f"HTTP {exc.code}: {detail}", status_code=exc.code) from exc

        target = Path(local_path) if local_path else Path(os.path.basename(remote_path.rstrip("/")) or "download.bin")
        if target.is_dir():
            target = target / (os.path.basename(remote_path.rstrip("/")) or "download.bin")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        return {"ok": True, "local_path": str(target.resolve()), "size_bytes": len(raw)}

    def pull_direct(
        self,
        session_ref: str,
        remote_path: str,
        local_path: str | Path | None = None,
        *,
        ttl_seconds: int = 900,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> dict[str, Any]:
        """Request a one-time direct HTTPS tunnel from Colab and stream heavy files without touching the VPS."""
        qref = urllib.parse.quote(session_ref, safe="")
        meta = self._request_json(
            "POST",
            f"/v1/sessions/{qref}/direct-download",
            {"remote_path": remote_path, "ttl_seconds": int(ttl_seconds)},
            timeout=120,
        )
        dl_url = meta["download_url"]
        total_size = int(meta.get("size_bytes") or 0)
        fname = meta.get("filename") or os.path.basename(remote_path.rstrip("/")) or "download.bin"
        target = Path(local_path) if local_path else Path(fname)
        if target.is_dir():
            target = target / fname
        target.parent.mkdir(parents=True, exist_ok=True)

        req = urllib.request.Request(dl_url, headers={"User-Agent": "colab-cli-hub/1.0.0"}, method="GET")
        downloaded = 0
        import time as _time
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                downloaded = 0
                with urllib.request.urlopen(req, timeout=300) as resp, open(target, "wb") as f:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)
                        if progress_cb:
                            progress_cb(downloaded, total_size)
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                if attempt < 3:
                    _time.sleep(3)
        if last_exc is not None:
            raise ColabHubError(f"Tải trực tiếp thất bại: {last_exc}") from last_exc

        return {
            "ok": True,
            "mode": "direct",
            "local_path": str(target.resolve()),
            "size_bytes": downloaded,
        }

    def keepalive(self, session_ref: str) -> dict[str, Any]:
        qref = urllib.parse.quote(session_ref, safe="")
        return self._request_json("POST", f"/v1/sessions/{qref}/keepalive", {}, timeout=60)

    def stop_session(self, session_ref: str) -> dict[str, Any]:
        qref = urllib.parse.quote(session_ref, safe="")
        return self._request_json("DELETE", f"/v1/sessions/{qref}", timeout=60)
