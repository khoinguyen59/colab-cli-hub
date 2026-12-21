"""Zero-dependency HTTPS client for Colab CLI Hub Broker."""

from __future__ import annotations

import base64
import json
import os
import re
import secrets
import ssl
import stat
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

DEFAULT_BROKER_URL = "https://nguyentrongkhoi.cv"
LEGACY_BROKER_URL = "https://colab-hub.tailc686ef.ts.net"
FALLBACK_BROKER_URLS: tuple[str, ...] = (
    DEFAULT_BROKER_URL,
    LEGACY_BROKER_URL,
)
CONFIG_DIR = Path.home() / ".colab-hub"
CONFIG_FILE = CONFIG_DIR / "config.json"
MAX_INLINE_BYTES = 50 * 1024 * 1024  # 50 MB via Broker proxy

# Scarce high-tier GPUs queue longer by default (10 minutes) before giving up.
SCARCE_GPUS = frozenset({"A100", "H100", "G4"})
DEFAULT_WAIT_STANDARD_SECONDS = 125
DEFAULT_WAIT_SCARCE_SECONDS = 600
MIN_WAIT_SECONDS = 15
MAX_WAIT_SECONDS = 3600
WAIT_PRESETS: dict[str, int] = {
    "fast": 60,
    "quick": 60,
    "normal": 125,
    "default": 125,
    "long": 600,
    "persist": 1800,
    "max": 1800,
}

_MARKER_BEGIN = "__COLAB_HUB_JSON_BEGIN__"
_MARKER_END = "__COLAB_HUB_JSON_END__"

# Public Let's Encrypt ISRG Root X2 (valid 2020-2040) so Windows Python without
# ISRG Root X2 cached in its local ROOT registry store still verifies TLS strictly.
_ISRG_ROOT_X2_PEM = (
    "-----BEGIN CERTIFICATE-----\n"
    "MIICGzCCAaGgAwIBAgIQQdKd0XLq7qeAwSxs6S+HUjAKBggqhkjOPQQDAzBPMQsw\n"
    "CQYDVQQGEwJVUzEpMCcGA1UEChMgSW50ZXJuZXQgU2VjdXJpdHkgUmVzZWFyY2gg\n"
    "R3JvdXAxFTATBgNVBAMTDElTUkcgUm9vdCBYMjAeFw0yMDA5MDQwMDAwMDBaFw00\n"
    "MDA5MTcxNjAwMDBaME8xCzAJBgNVBAYTAlVTMSkwJwYDVQQKEyBJbnRlcm5ldCBT\n"
    "ZWN1cml0eSBSZXNlYXJjaCBHcm91cDEVMBMGA1UEAxMMSVNSRyBSb290IFgyMHYw\n"
    "EAYHKoZIzj0CAQYFK4EEACIDYgAEzZvVn4CDCuwJSvMWSj5cz3es3mcFDR0HttwW\n"
    "+1qLFNvicWDEukWVEYmO6gbf9yoWHKS5xcUy4APgHoIYOIvXRdgKam7mAHf7AlF9\n"
    "ItgKbppbd9/w+kHsOdx1ymgHDB/qo0IwQDAOBgNVHQ8BAf8EBAMCAQYwDwYDVR0T\n"
    "AQH/BAUwAwEB/zAdBgNVHQ4EFgQUfEKWrt5LSDv6kviejM9ti6lyN5UwCgYIKoZI\n"
    "zj0EAwMDaAAwZQIwe3lORlCEwkSHRhtFcP9Ymd70/aTSVaYgLXTWNLxBo1BfASdW\n"
    "tL4ndQavEi51mI38AjEAi/V3bNTIZargCyzuFJ0nN6T5U6VR5CmD1/iQMVtCnwr1\n"
    "/q4AaOeMSQ+2b1tbFfLn\n"
    "-----END CERTIFICATE-----\n"
)


def default_wait_seconds(accelerator: str | None) -> int:
    """Return default allocation wait budget in seconds (600s for A100/H100/G4, 125s otherwise)."""
    accel = (accelerator or "CPU").strip().upper()
    if accel in SCARCE_GPUS:
        return DEFAULT_WAIT_SCARCE_SECONDS
    return DEFAULT_WAIT_STANDARD_SECONDS


def parse_wait_seconds(value: str | int | None, accelerator: str | None = None) -> int:
    """Parse flexible wait duration: None (auto by GPU), preset (fast/normal/long/persist), or '90', '5m', '10m', '1h'."""
    if value is None:
        return default_wait_seconds(accelerator)
    if isinstance(value, int):
        secs = value
    else:
        raw = str(value).strip().lower()
        if not raw or raw == "auto":
            return default_wait_seconds(accelerator)
        if raw in WAIT_PRESETS:
            secs = WAIT_PRESETS[raw]
        else:
            m = re.fullmatch(r"(\d+)\s*([smh]?)", raw)
            if not m:
                raise ColabHubError(
                    f"Gia tri --wait khong hop le: '{value}'. "
                    "Dung so giay (vd: 120), don vi thoi gian (vd: 90s, 5m, 10m, 1h), "
                    "hoac che do san (fast, normal, long, persist)."
                )
            num = int(m.group(1))
            unit = m.group(2) or "s"
            mult = {"s": 1, "m": 60, "h": 3600}[unit]
            secs = num * mult
    return max(MIN_WAIT_SECONDS, min(MAX_WAIT_SECONDS, int(secs)))


def _build_ssl_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    try:
        ctx.load_verify_locations(cadata=_ISRG_ROOT_X2_PEM)
    except Exception:
        pass
    return ctx


def _extract_marked_json(stdout: str) -> tuple[dict[str, Any] | None, str]:
    """Extract JSON payload wrapped between sentinel markers, returning (data, remaining_stdout)."""
    b_idx = stdout.rfind(_MARKER_BEGIN)
    e_idx = stdout.rfind(_MARKER_END)
    if b_idx == -1 or e_idx == -1 or e_idx <= b_idx:
        return None, stdout
    raw_json = stdout[b_idx + len(_MARKER_BEGIN) : e_idx].strip()
    rest = (stdout[:b_idx] + stdout[e_idx + len(_MARKER_END) :]).strip()
    try:
        return json.loads(raw_json), rest
    except Exception:
        return None, stdout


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


def save_config(key: str, url: str | None = None) -> Path:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    payload: dict[str, str] = {"key": key.strip()}
    if url and url.strip().rstrip("/") != DEFAULT_BROKER_URL:
        payload["url"] = url.strip().rstrip("/")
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
        explicit_url = (base_url or os.environ.get("COLAB_HUB_URL") or "").strip().rstrip("/")
        saved_url = (saved.get("url") or "").strip().rstrip("/")
        resolved_url = explicit_url or saved_url or DEFAULT_BROKER_URL
        resolved_key = (api_key or os.environ.get("COLAB_HUB_KEY") or saved.get("key") or "").strip()

        if not resolved_key:
            raise ColabHubError(
                "Chưa đăng nhập. Hãy chạy lệnh `colab login` rồi nhập API Key (hoặc đặt biến môi trường COLAB_HUB_KEY)."
            )
        self.base_url = resolved_url
        self._candidate_urls = self._build_candidate_urls(resolved_url)
        self.api_key = resolved_key
        self._ssl_ctx = _build_ssl_context()

    @staticmethod
    def _build_candidate_urls(primary_url: str) -> list[str]:
        candidates: list[str] = [primary_url]
        env_fallbacks = [
            u.strip().rstrip("/")
            for u in (os.environ.get("COLAB_HUB_FALLBACK_URL") or "").split(",")
            if u.strip()
        ]
        for fb in env_fallbacks:
            if fb not in candidates:
                candidates.append(fb)
        if primary_url in FALLBACK_BROKER_URLS:
            for fb in FALLBACK_BROKER_URLS:
                if fb not in candidates:
                    candidates.append(fb)
        return candidates

    def _headers(self, content_type: str | None = "application/json") -> dict[str, str]:
        hdr = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
            "User-Agent": "colab-cli-hub/1.4.0",
        }
        if content_type:
            hdr["Content-Type"] = content_type
        return hdr

    @staticmethod
    def _is_gateway_http_error(exc: urllib.error.HTTPError, err_body: str) -> bool:
        if exc.code not in (502, 503, 504, 520, 521, 522, 523, 524, 525, 526, 530):
            return False
        try:
            parsed = json.loads(err_body)
            if isinstance(parsed, dict) and "detail" in parsed:
                return False
        except Exception:
            pass
        return True

    def _open_with_failover(
        self,
        method: str,
        path: str,
        data: bytes | None = None,
        *,
        content_type: str | None = None,
        timeout: int = 120,
    ) -> bytes:
        ordered = [self.base_url] + [u for u in self._candidate_urls if u != self.base_url]
        last_network_err: tuple[str, str] | None = None
        for idx, cand_url in enumerate(ordered):
            has_next = idx + 1 < len(ordered)
            req = urllib.request.Request(
                f"{cand_url}{path}",
                data=data,
                headers=self._headers(content_type),
                method=method,
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout, context=self._ssl_ctx) as resp:
                    raw = resp.read()
                if cand_url != self.base_url:
                    self.base_url = cand_url
                return raw
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")
                if has_next and self._is_gateway_http_error(exc, err_body):
                    last_network_err = (cand_url, f"HTTP {exc.code}")
                    continue
                detail = err_body[:400]
                try:
                    parsed = json.loads(err_body)
                    if isinstance(parsed, dict) and parsed.get("detail"):
                        detail = str(parsed["detail"])
                except Exception:
                    pass
                raise ColabHubError(f"HTTP {exc.code}: {detail}", status_code=exc.code) from exc
            except urllib.error.URLError as exc:
                last_network_err = (cand_url, str(exc.reason))
                if has_next:
                    continue
                raise ColabHubError(f"Không kết nối được tới Broker ({cand_url}): {exc.reason}") from exc
            except (TimeoutError, ssl.SSLError, ConnectionResetError) as exc:
                last_network_err = (cand_url, str(exc))
                if has_next:
                    continue
                raise ColabHubError(f"Không kết nối được tới Broker ({cand_url}): {exc}") from exc
        failed_url, failed_reason = last_network_err or (self.base_url, "unknown error")
        raise ColabHubError(f"Không kết nối được tới Broker ({failed_url}): {failed_reason}")

    def _request_json(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        timeout: int = 120,
    ) -> dict[str, Any]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        raw_bytes = self._open_with_failover(
            method,
            path,
            data=data,
            content_type="application/json" if data is not None else None,
            timeout=timeout,
        )
        raw = raw_bytes.decode("utf-8", errors="replace")
        return json.loads(raw) if raw.strip() else {}

    # -------------------- Core Session & Account Methods --------------------

    def me(self) -> dict[str, Any]:
        return self._request_json("GET", "/v1/me", timeout=30)

    def sessions(self, *, include_stopped: bool = False) -> list[dict[str, Any]]:
        qs = "?all=true" if include_stopped else ""
        res = self._request_json("GET", f"/v1/sessions{qs}", timeout=30)
        return list(res.get("sessions") or [])

    def resolve_session(self, session_ref: str | None = None) -> str:
        """Resolve explicit session name/id, or auto-select when exactly 1 session is active."""
        if session_ref and session_ref.strip():
            return session_ref.strip()
        active = self.sessions(include_stopped=False)
        if len(active) == 1:
            return str(active[0]["session_name"])
        if not active:
            raise ColabHubError(
                "Không có phiên Colab nào đang chạy. Hãy tạo phiên mới bằng `colab new --gpu T4`."
            )
        names = ", ".join(str(s["session_name"]) for s in active)
        raise ColabHubError(
            f"Đang có {len(active)} phiên hoạt động ({names}). Vui lòng chỉ định `-s <tên_phiên>`."
        )

    def create_session(
        self,
        *,
        session_name: str | None = None,
        gpu: str | None = None,
        tpu: str | None = None,
        high_mem: bool = False,
        wait_seconds: int | str | None = None,
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        if gpu and tpu:
            raise ColabHubError("Không thể chọn đồng thời cả `--gpu` và `--tpu`.")
        accel = (gpu or tpu or "CPU").strip().upper()
        total_budget = parse_wait_seconds(wait_seconds, accel)

        payload = {
            "session_name": session_name,
            "gpu": accel,
            "high_mem": bool(high_mem),
            "wait_seconds": int(total_budget),
        }

        # Preferred path: server-side continuous parallel allocation job (/v1/sessions/jobs)
        # Keeps 1 fixed nbh per account for the full duration (e.g. 10m) with zero proxy timeout.
        try:
            started = self._request_json("POST", "/v1/sessions/jobs", payload, timeout=30)
            job = started.get("job") or started
            job_id = str(job.get("job_id") or "")
        except ColabHubError as exc:
            if exc.status_code != 404:
                raise
            # Graceful fallback for older Broker servers without /v1/sessions/jobs
            res = self._request_json("POST", "/v1/sessions", payload, timeout=max(180, total_budget + 60))
            return res.get("session") or res

        if not job_id:
            raise ColabHubError("Broker không trả về job_id hợp lệ khi tạo hàng đợi cấp GPU.")

        qjob = urllib.parse.quote(job_id, safe="")
        last_report_ts = 0.0
        last_sig = ""
        poll_failures = 0

        try:
            while True:
                status = str(job.get("status") or "")
                if status == "succeeded" and job.get("session"):
                    sess = dict(job["session"])
                    sess.setdefault("total_elapsed_sec", job.get("elapsed_sec"))
                    return sess
                if status == "failed":
                    raise ColabHubError(
                        str(job.get("error") or f"Không cấp được '{accel}' lúc này."),
                        status_code=int(job.get("status_code") or 503),
                    )
                if status == "cancelled":
                    raise ColabHubError("Yêu cầu cấp GPU đã bị hủy.", status_code=499)

                now = time.monotonic()
                sig = f"{job.get('racing_active')}|{job.get('status_counts')}"
                if progress_cb and (now - last_report_ts >= 6.0 or (sig != last_sig and now - last_report_ts >= 2.0)):
                    progress_cb(job)
                    last_report_ts = now
                    last_sig = sig

                time.sleep(2.0)
                try:
                    polled = self._request_json("GET", f"/v1/sessions/jobs/{qjob}", timeout=30)
                    job = polled.get("job") or polled
                    poll_failures = 0
                except ColabHubError as exc:
                    if exc.status_code in (401, 403, 404):
                        raise
                    poll_failures += 1
                    if poll_failures >= 10:
                        raise
                    time.sleep(2.0)
        except KeyboardInterrupt:
            try:
                self._request_json("DELETE", f"/v1/sessions/jobs/{qjob}", timeout=10)
            except Exception:
                pass
            raise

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

    def keepalive(self, session_ref: str) -> dict[str, Any]:
        qref = urllib.parse.quote(session_ref, safe="")
        return self._request_json("POST", f"/v1/sessions/{qref}/keepalive", {}, timeout=60)

    def stop_session(self, session_ref: str) -> dict[str, Any]:
        qref = urllib.parse.quote(session_ref, safe="")
        return self._request_json("DELETE", f"/v1/sessions/{qref}", timeout=60)

    # -------------------- File Management (upload / download / ls / rm) --------------------

    def upload_file(
        self,
        session_ref: str,
        local_path: str | Path,
        remote_path: str | None = None,
    ) -> dict[str, Any]:
        lp = Path(local_path)
        if not lp.is_file():
            raise ColabHubError(f"Không tìm thấy file cục bộ: '{lp}'")
        size = lp.stat().st_size
        if size > MAX_INLINE_BYTES:
            raise ColabHubError(
                f"File '{lp.name}' nặng {size / 1024 / 1024:.1f} MB (> 50 MB). "
                "Không nên tải file lớn qua Broker - hãy tải trực tiếp trên Colab bằng gdown (Google Drive) hoặc huggingface_hub."
            )
        target_remote = (remote_path or "").strip() or f"/content/{lp.name}"
        raw = lp.read_bytes()
        qref = urllib.parse.quote(session_ref, safe="")
        return self._request_json(
            "POST",
            f"/v1/sessions/{qref}/push",
            {
                "remote_path": target_remote,
                "content_base64": base64.b64encode(raw).decode("ascii"),
            },
            timeout=180,
        )

    def download_file(
        self,
        session_ref: str,
        remote_path: str,
        local_path: str | Path | None = None,
    ) -> dict[str, Any]:
        qref = urllib.parse.quote(session_ref, safe="")
        qs = urllib.parse.urlencode({"remote_path": remote_path})
        raw = self._open_with_failover(
            "GET",
            f"/v1/sessions/{qref}/pull?{qs}",
            content_type=None,
            timeout=180,
        )

        target = Path(local_path) if local_path else Path(os.path.basename(remote_path.rstrip("/")) or "download.bin")
        if target.is_dir():
            target = target / (os.path.basename(remote_path.rstrip("/")) or "download.bin")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        return {"ok": True, "local_path": str(target.resolve()), "size_bytes": len(raw)}

    def download_direct(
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

        req = urllib.request.Request(dl_url, headers={"User-Agent": "colab-cli-hub/1.4.0"}, method="GET")
        downloaded = 0
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                downloaded = 0
                with urllib.request.urlopen(req, timeout=300, context=self._ssl_ctx) as resp, open(target, "wb") as f:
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
                    time.sleep(3)
        if last_exc is not None:
            raise ColabHubError(f"Tải trực tiếp thất bại: {last_exc}") from last_exc

        return {
            "ok": True,
            "mode": "direct",
            "local_path": str(target.resolve()),
            "size_bytes": downloaded,
        }

    def ls_files(self, session_ref: str, remote_path: str = "/content") -> dict[str, Any]:
        target = (remote_path or "/content").strip() or "/content"
        if not target.startswith("/"):
            target = f"/content/{target}"
        code = (
            "import json, os\n"
            "from datetime import datetime, timezone\n"
            f"_target = {json.dumps(target)}\n"
            "if not os.path.exists(_target):\n"
            f"    print({_MARKER_BEGIN!r} + json.dumps({{'ok': False, 'error': f'Không tìm thấy đường dẫn: {{_target}}'}}) + {_MARKER_END!r})\n"
            "else:\n"
            "    _entries = []\n"
            "    if os.path.isdir(_target):\n"
            "        for _name in sorted(os.listdir(_target)):\n"
            "            _full = os.path.join(_target, _name)\n"
            "            try:\n"
            "                _st = os.lstat(_full)\n"
            "                _is_dir = os.path.isdir(_full)\n"
            "                _entries.append({\n"
            "                    'name': _name,\n"
            "                    'path': _full,\n"
            "                    'type': 'dir' if _is_dir else 'file',\n"
            "                    'size': 0 if _is_dir else int(_st.st_size),\n"
            "                    'mtime': datetime.fromtimestamp(_st.st_mtime, tz=timezone.utc).strftime('%Y-%m-%d %H:%M:%S'),\n"
            "                })\n"
            "            except OSError:\n"
            "                pass\n"
            "    else:\n"
            "        _st = os.lstat(_target)\n"
            "        _entries.append({\n"
            "            'name': os.path.basename(_target),\n"
            "            'path': _target,\n"
            "            'type': 'file',\n"
            "            'size': int(_st.st_size),\n"
            "            'mtime': datetime.fromtimestamp(_st.st_mtime, tz=timezone.utc).strftime('%Y-%m-%d %H:%M:%S'),\n"
            "        })\n"
            f"    print({_MARKER_BEGIN!r} + json.dumps({{'ok': True, 'path': _target, 'entries': _entries}}) + {_MARKER_END!r})\n"
        )
        res = self.exec(session_ref, code, shell=False, timeout=60)
        data, _ = _extract_marked_json(res.get("stdout") or "")
        if not data:
            raise ColabHubError(res.get("stderr") or res.get("error") or "Không đọc được danh sách file trên Colab.")
        if not data.get("ok"):
            raise ColabHubError(str(data.get("error") or "Lỗi liệt kê thư mục."), status_code=404)
        return data

    def rm_files(self, session_ref: str, paths: list[str], *, recursive: bool = False) -> dict[str, Any]:
        if not paths:
            raise ColabHubError("Cần chỉ định ít nhất 1 đường dẫn file/thư mục để xóa.")
        norm_paths: list[str] = []
        protected = {"/", "/content", "/root", "/tmp", "/usr", "/bin", "/etc"}
        for raw in paths:
            p = raw.strip().replace("\\", "/")
            if not p:
                continue
            if not p.startswith("/"):
                p = f"/content/{p}"
            norm = os.path.normpath(p).replace("\\", "/")
            if norm in protected:
                raise ColabHubError(f"Từ chối xóa thư mục hệ thống: '{norm}'")
            norm_paths.append(norm)
        if not norm_paths:
            raise ColabHubError("Đường dẫn xóa không hợp lệ.")

        code = (
            "import json, os, shutil\n"
            f"_paths = {json.dumps(norm_paths)}\n"
            f"_rec = {bool(recursive)!r}\n"
            "_removed, _errors = [], []\n"
            "for _p in _paths:\n"
            "    if not os.path.lexists(_p):\n"
            "        _errors.append(f'Không tìm thấy: {_p}')\n"
            "        continue\n"
            "    try:\n"
            "        if os.path.isdir(_p) and not os.path.islink(_p):\n"
            "            if not _rec:\n"
            "                _errors.append(f'{_p} là thư mục (hãy thêm cờ -r để xóa thư mục)')\n"
            "                continue\n"
            "            shutil.rmtree(_p)\n"
            "        else:\n"
            "            os.remove(_p)\n"
            "        _removed.append(_p)\n"
            "    except Exception as _e:\n"
            "        _errors.append(f'{_p}: {_e}')\n"
            f"print({_MARKER_BEGIN!r} + json.dumps({{'ok': len(_errors) == 0, 'removed': _removed, 'errors': _errors}}) + {_MARKER_END!r})\n"
        )
        res = self.exec(session_ref, code, shell=False, timeout=120)
        data, _ = _extract_marked_json(res.get("stdout") or "")
        if not data:
            raise ColabHubError(res.get("stderr") or res.get("error") or "Không thể xóa file trên Colab.")
        if not data.get("ok"):
            raise ColabHubError("; ".join(data.get("errors") or ["Xóa thất bại."]))
        return data

    # -------------------- Package Installation & Notebook Execution --------------------

    def install_packages(
        self,
        session_ref: str,
        *,
        packages: list[str] | None = None,
        requirements_file: str | Path | None = None,
        upgrade: bool = False,
        timeout: int = 600,
    ) -> dict[str, Any]:
        pkgs = [p.strip() for p in (packages or []) if p and p.strip()]
        remote_req: str | None = None
        if requirements_file is not None:
            lp = Path(requirements_file)
            if not lp.is_file():
                raise ColabHubError(f"Không tìm thấy file requirements: '{lp}'")
            remote_req = f"/tmp/colab_req_{secrets.token_hex(4)}.txt"
            self.upload_file(session_ref, lp, remote_req)

        if not pkgs and not remote_req:
            raise ColabHubError("Cần chỉ định tên thư viện hoặc cờ `-r <requirements.txt>`.")

        code = (
            "import os, shutil, subprocess, sys\n"
            f"_pkgs = {pkgs!r}\n"
            f"_req = {remote_req!r}\n"
            f"_upg = {bool(upgrade)!r}\n"
            "_uv = shutil.which('uv')\n"
            "if _uv:\n"
            "    _cmd = [_uv, 'pip', 'install', '--system']\n"
            "else:\n"
            "    _cmd = [sys.executable, '-m', 'pip', 'install']\n"
            "if _upg:\n"
            "    _cmd.append('--upgrade')\n"
            "if _req:\n"
            "    _cmd.extend(['-r', _req])\n"
            "_cmd.extend(_pkgs)\n"
            "try:\n"
            "    _p = subprocess.run(_cmd, text=True, capture_output=True)\n"
            "    if _p.stdout: sys.stdout.write(_p.stdout)\n"
            "    if _p.stderr: sys.stderr.write(_p.stderr)\n"
            "    if _p.returncode != 0:\n"
            "        raise SystemExit(_p.returncode)\n"
            "finally:\n"
            "    if _req and os.path.exists(_req):\n"
            "        try: os.remove(_req)\n"
            "        except OSError: pass\n"
        )
        return self.exec(session_ref, code, shell=False, timeout=timeout)

    def exec_notebook(
        self,
        session_ref: str,
        local_ipynb: str | Path,
        *,
        output_ipynb: str | Path | None = None,
        output_image: str | Path | None = None,
        timeout: int = 600,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> dict[str, Any]:
        """Upload a local .ipynb, execute all cells directly inside the live Colab IPython kernel,
        save the fully populated .ipynb (text, tables, plots), and download requested outputs."""
        lp = Path(local_ipynb)
        if not lp.is_file():
            raise ColabHubError(f"Không tìm thấy file notebook: '{lp}'")

        remote_in = f"/content/{lp.name}"
        self.upload_file(session_ref, lp, remote_in)

        if output_ipynb:
            out_name = Path(output_ipynb).name
            if not out_name.lower().endswith(".ipynb"):
                out_name += ".ipynb"
            if out_name == lp.name:
                out_name = f"{lp.stem}_executed.ipynb"
        else:
            out_name = f"{lp.stem}_executed.ipynb"
        remote_out = f"/content/{out_name}"
        img_prefix = f"/tmp/colab_nb_img_{secrets.token_hex(4)}"

        runner = (
            "import base64, json, os, sys, traceback\n"
            "from IPython.utils.capture import capture_output\n"
            f"_in = {json.dumps(remote_in)}\n"
            f"_out = {json.dumps(remote_out)}\n"
            f"_want_img = {bool(output_image)!r}\n"
            f"_img_prefix = {json.dumps(img_prefix)}\n"
            "_ip = get_ipython()\n"
            "_nb = json.loads(open(_in, encoding='utf-8-sig').read())\n"
            "_cells = _nb.get('cells') or []\n"
            "_saved_imgs = []\n"
            "_img_idx = 0\n"
            "_exec_cnt = 0\n"
            "_failed_err = None\n"
            "_collected_out = []\n"
            "_collected_err = []\n"
            "for _c in _cells:\n"
            "    if _c.get('cell_type') != 'code':\n"
            "        continue\n"
            "    _src_raw = _c.get('source') or ''\n"
            "    _src = ''.join(_src_raw) if isinstance(_src_raw, list) else str(_src_raw)\n"
            "    if not _src.strip():\n"
            "        _c['outputs'] = []\n"
            "        _c['execution_count'] = None\n"
            "        continue\n"
            "    _exec_cnt += 1\n"
            "    _c['execution_count'] = _exec_cnt\n"
            "    _outs = []\n"
            "    with capture_output(stdout=True, stderr=True, display=True) as _cap:\n"
            "        _res = _ip.run_cell(_src, store_history=False, silent=False)\n"
            "    if _cap.stdout:\n"
            "        _outs.append({'output_type': 'stream', 'name': 'stdout', 'text': _cap.stdout.splitlines(keepends=True)})\n"
            "        _collected_out.append(_cap.stdout)\n"
            "    if _cap.stderr:\n"
            "        _outs.append({'output_type': 'stream', 'name': 'stderr', 'text': _cap.stderr.splitlines(keepends=True)})\n"
            "        _collected_err.append(_cap.stderr)\n"
            "    for _ro in (_cap.outputs or []):\n"
            "        _d = {}\n"
            "        for _k, _v in dict(_ro.data or {}).items():\n"
            "            _d[_k] = base64.b64encode(_v).decode('ascii') if isinstance(_v, (bytes, bytearray)) else _v\n"
            "        _m = dict(_ro.metadata or {})\n"
            "        _outs.append({'output_type': 'display_data', 'data': _d, 'metadata': _m})\n"
            "        if _want_img and 'image/png' in _d:\n"
            "            _raw_img = base64.b64decode(_d['image/png'])\n"
            "            _img_idx += 1\n"
            "            _ip_path = f'{_img_prefix}_{_img_idx}.png'\n"
            "            open(_ip_path, 'wb').write(_raw_img)\n"
            "            _saved_imgs.append(_ip_path)\n"
            "    if _res.result is not None:\n"
            "        _fd_raw, _fm = _ip.display_formatter.format(_res.result)\n"
            "        _fd = {k: (base64.b64encode(v).decode('ascii') if isinstance(v, (bytes, bytearray)) else v) for k, v in dict(_fd_raw or {}).items()}\n"
            "        _outs.append({'output_type': 'execute_result', 'execution_count': _exec_cnt, 'data': _fd, 'metadata': dict(_fm or {})})\n"
            "        if 'text/plain' in _fd and not str(_fd['text/plain']).startswith('<Figure '):\n"
            "            _collected_out.append(str(_fd['text/plain']) + '\\n')\n"
            "    _err_obj = _res.error_before_exec or _res.error_in_exec\n"
            "    if _err_obj is not None:\n"
            "        _tb = traceback.format_exception(type(_err_obj), _err_obj, _err_obj.__traceback__)\n"
            "        _outs.append({'output_type': 'error', 'ename': type(_err_obj).__name__, 'evalue': str(_err_obj), 'traceback': _tb})\n"
            "        _collected_err.append(''.join(_tb))\n"
            "        _c['outputs'] = _outs\n"
            "        _failed_err = f'{type(_err_obj).__name__}: {_err_obj}'\n"
            "        break\n"
            "    _c['outputs'] = _outs\n"
            "open(_out, 'w', encoding='utf-8').write(json.dumps(_nb, indent=1, ensure_ascii=False))\n"
            "if _collected_out:\n"
            "    sys.stdout.write(''.join(_collected_out))\n"
            "if _collected_err:\n"
            "    sys.stderr.write(''.join(_collected_err))\n"
            "_meta = {\n"
            "    'ok': _failed_err is None,\n"
            "    'error': _failed_err,\n"
            "    'remote_output': _out,\n"
            "    'cell_count': len(_cells),\n"
            "    'executed_cells': _exec_cnt,\n"
            "    'remote_images': _saved_imgs,\n"
            "}\n"
            f"print('\\n' + {_MARKER_BEGIN!r} + json.dumps(_meta) + {_MARKER_END!r})\n"
        )
        res = self.exec(session_ref, runner, shell=False, timeout=timeout)
        meta, clean_stdout = _extract_marked_json(res.get("stdout") or "")
        if not meta:
            return {
                "ok": False,
                "exit_code": int(res.get("exit_code") or 1),
                "remote_input": remote_in,
                "remote_output": remote_out,
                "stdout": clean_stdout,
                "stderr": res.get("stderr") or res.get("error") or "",
            }

        actual_remote_out = str(meta.get("remote_output") or remote_out)
        local_saved: str | None = None
        if output_ipynb:
            try:
                dl = self.download_file(session_ref, actual_remote_out, output_ipynb)
            except ColabHubError as exc:
                if exc.status_code == 413:
                    dl = self.download_direct(
                        session_ref, actual_remote_out, output_ipynb, progress_cb=progress_cb
                    )
                else:
                    raise
            local_saved = dl.get("local_path")

        saved_local_images: list[str] = []
        remote_imgs = list(meta.get("remote_images") or [])
        if output_image and remote_imgs:
            base_img = Path(output_image)
            for idx, r_img in enumerate(remote_imgs, start=1):
                if len(remote_imgs) == 1:
                    dst = base_img
                else:
                    suffix = base_img.suffix or ".png"
                    dst = base_img.with_name(f"{base_img.stem}_{idx}{suffix}")
                dl_img = self.download_file(session_ref, r_img, dst)
                saved_local_images.append(str(dl_img["local_path"]))

        ok = bool(meta.get("ok"))
        return {
            "ok": ok,
            "exit_code": 0 if ok else 1,
            "error": meta.get("error"),
            "remote_input": remote_in,
            "remote_output": actual_remote_out,
            "local_output": local_saved,
            "output_images": saved_local_images,
            "cell_count": int(meta.get("cell_count") or 0),
            "executed_cells": int(meta.get("executed_cells") or 0),
            "stdout": clean_stdout,
            "stderr": res.get("stderr") or "",
        }

    # -------------------- Google Drive 60 TB Vault & Overnight Background Jobs --------------------

    def save_to_drive(
        self,
        session_ref: str,
        remote_paths: list[str],
        *,
        label: str | None = None,
    ) -> dict[str, Any]:
        """Upload files/folders directly from Colab to the public 60 TB Google Drive vault and return links."""
        qref = urllib.parse.quote(session_ref, safe="")
        return self._request_json(
            "POST",
            f"/v1/sessions/{qref}/save",
            {"remote_paths": list(remote_paths), "label": label},
            timeout=1860,
        )

    def list_artifacts(self, *, limit: int = 50) -> list[dict[str, Any]]:
        qs = urllib.parse.urlencode({"limit": int(limit)})
        res = self._request_json("GET", f"/v1/artifacts?{qs}", timeout=30)
        return list(res.get("artifacts") or [])

    def submit_job(
        self,
        session_ref: str,
        *,
        job_type: str = "script",
        label: str | None = None,
        local_file: str | Path | None = None,
        remote_path: str | None = None,
        shell_cmd: str | None = None,
        save_paths: list[str] | None = None,
        auto_stop: bool = False,
        sync_interval_minutes: int = 0,
        script_args: list[str] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "session": session_ref,
            "job_type": job_type,
            "label": label,
            "remote_path": remote_path,
            "shell_cmd": shell_cmd,
            "save_paths": list(save_paths or []),
            "auto_stop": bool(auto_stop),
            "sync_interval_minutes": int(sync_interval_minutes or 0),
            "script_args": list(script_args or []),
        }
        if local_file is not None:
            lp = Path(local_file)
            if not lp.is_file():
                raise ColabHubError(f"Không tìm thấy file cục bộ: '{lp}'")
            raw = lp.read_bytes()
            if len(raw) > MAX_INLINE_BYTES:
                raise ColabHubError(f"File '{lp.name}' vượt giới hạn 50 MB cho upload inline.")
            payload["content_base64"] = base64.b64encode(raw).decode("ascii")
            payload["filename"] = lp.name
            if not label:
                payload["label"] = lp.name
        res = self._request_json("POST", "/v1/jobs", payload, timeout=180)
        return res.get("job") or res

    def list_jobs(self, *, limit: int = 50) -> list[dict[str, Any]]:
        qs = urllib.parse.urlencode({"limit": int(limit)})
        res = self._request_json("GET", f"/v1/jobs?{qs}", timeout=30)
        return list(res.get("jobs") or [])

    def get_job(self, job_id: str) -> dict[str, Any]:
        qjob = urllib.parse.quote(job_id, safe="")
        res = self._request_json("GET", f"/v1/jobs/{qjob}", timeout=30)
        return res.get("job") or res

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        qjob = urllib.parse.quote(job_id, safe="")
        res = self._request_json("DELETE", f"/v1/jobs/{qjob}", timeout=45)
        return res.get("job") or res
