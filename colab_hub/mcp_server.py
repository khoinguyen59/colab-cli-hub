"""Zero-dependency MCP Server (JSON-RPC 2.0 over stdio) for AI Agents.

Works out-of-the-box in Antigravity, Claude Code, Cursor, Codex, and Windsurf.
Reads credentials from ``~/.colab-hub/config.json`` created by ``colab login``
(or from environment variable ``COLAB_HUB_KEY``).
"""

from __future__ import annotations

import json
import sys
from typing import Any

from colab_hub import __version__
from colab_hub.client import ColabHubClient, ColabHubError

TOOLS: list[dict[str, Any]] = [
    {
        "name": "colab_status",
        "description": "Xem trạng thái phiên Colab, hạn mức Compute Units (CU) và danh sách GPU/TPU được phép dùng.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "colab_usage",
        "description": "Xem chi tiết số Compute Units (CU) đã dùng, hạn mức tối đa và phần còn lại của API Key.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "colab_sessions",
        "description": "Liệt kê các phiên Google Colab của API Key hiện tại.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "all": {"type": "boolean", "description": "Hiển thị cả các phiên đã dừng", "default": False},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "colab_new",
        "description": "Tạo một phiên Google Colab mới (CPU mặc định, hoặc chỉ định gpu / tpu). Với A100/H100/G4 mặc định tự treo chờ tối đa 10 phút.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_name": {"type": "string", "description": "Tên phiên dễ nhớ (ví dụ: train1)"},
                "gpu": {"type": "string", "description": "Loại GPU: T4, L4, G4, A100, H100"},
                "tpu": {"type": "string", "description": "Loại TPU: v5e1, v6e1"},
                "high_mem": {"type": "boolean", "description": "Tùy chọn bật High-RAM (mặc định false = Standard RAM để tiết kiệm CU)", "default": False},
                "wait": {
                    "type": "string",
                    "description": "Thời gian treo chờ cấp máy (mặc định 10m cho A100/H100/G4, 125s cho loại khác; hỗ trợ fast, normal, long, persist hoặc 60s, 5m, 15m)",
                },
                "wait_seconds": {
                    "type": "integer",
                    "description": "Thời gian chờ cấp máy tính bằng giây (tùy chọn thay cho wait)",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "colab_exec",
        "description": "Chạy code Python hoặc lệnh bash shell (shell=true) trên phiên Colab đang hoạt động.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session": {"type": "string", "description": "Tên phiên (bỏ trống để tự chọn nếu chỉ có 1 phiên đang chạy)"},
                "code": {"type": "string", "description": "Mã Python hoặc lệnh bash cần chạy"},
                "shell": {"type": "boolean", "description": "Đặt true để chạy lệnh bash shell", "default": False},
                "timeout": {"type": "integer", "description": "Timeout (giây, mặc định 300, tối đa 1800)", "default": 300},
            },
            "required": ["code"],
            "additionalProperties": False,
        },
    },
    {
        "name": "colab_install",
        "description": "Cài đặt thư viện Python lên phiên Colab (ưu tiên uv, dự phòng pip).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session": {"type": "string", "description": "Tên phiên (bỏ trống nếu chỉ có 1 phiên)"},
                "packages": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Danh sách tên gói Python cần cài",
                },
                "requirements_file": {"type": "string", "description": "Đường dẫn file requirements.txt cục bộ"},
                "upgrade": {"type": "boolean", "description": "Nâng cấp gói lên bản mới nhất", "default": False},
                "timeout": {"type": "integer", "description": "Timeout cài đặt (giây)", "default": 600},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "colab_ls",
        "description": "Liệt kê file và thư mục trên máy ảo Colab.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session": {"type": "string", "description": "Tên phiên (bỏ trống nếu chỉ có 1 phiên)"},
                "path": {"type": "string", "description": "Đường dẫn thư mục trên Colab (mặc định /content)", "default": "/content"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "colab_upload",
        "description": "Tải file nhỏ (<= 50 MB) từ máy cục bộ lên Google Colab. Với dataset > 50 MB, dùng colab_exec (shell=true) với gdown hoặc huggingface_hub.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session": {"type": "string", "description": "Tên phiên (bỏ trống nếu chỉ có 1 phiên)"},
                "local_path": {"type": "string", "description": "Đường dẫn file trên máy cục bộ"},
                "remote_path": {"type": "string", "description": "Đường dẫn đích trên Colab (mặc định /content/<tên_file>)"},
            },
            "required": ["local_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "colab_download",
        "description": "Tải file kết quả từ Colab về máy. Đặt direct=true (hoặc tự chuyển khi > 50 MB) để tải trực tiếp không qua máy chủ trung gian.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session": {"type": "string", "description": "Tên phiên (bỏ trống nếu chỉ có 1 phiên)"},
                "remote_path": {"type": "string", "description": "Đường dẫn file trên Colab"},
                "local_path": {"type": "string", "description": "Đường dẫn lưu cục bộ"},
                "direct": {"type": "boolean", "description": "Mở link tải trực tiếp từ Colab (cho file nặng > 50 MB)", "default": False},
            },
            "required": ["remote_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "colab_rm",
        "description": "Xóa file hoặc thư mục (recursive=true) trên Colab.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session": {"type": "string", "description": "Tên phiên (bỏ trống nếu chỉ có 1 phiên)"},
                "paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Danh sách đường dẫn trên Colab cần xóa",
                },
                "recursive": {"type": "boolean", "description": "Xóa đệ quy cả thư mục", "default": False},
            },
            "required": ["paths"],
            "additionalProperties": False,
        },
    },
    {
        "name": "colab_keepalive",
        "description": "Giữ sống phiên Google Colab trong quá trình huấn luyện kéo dài.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session": {"type": "string", "description": "Tên phiên (bỏ trống nếu chỉ có 1 phiên)"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "colab_stop",
        "description": "Tắt và giải phóng GPU/TPU của phiên Google Colab sau khi hoàn thành (BẮT BUỘC gọi sau khi lưu kết quả để tiết kiệm CU).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session": {"type": "string", "description": "Tên phiên (bỏ trống nếu chỉ có 1 phiên)"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "colab_save",
        "description": "Đẩy trực tiếp file/thư mục (checkpoint nặng, data, .ipynb) từ Colab lên Google Drive 60 TB và trả về link tải công khai.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session": {"type": "string", "description": "Tên phiên (bỏ trống nếu chỉ có 1 phiên)"},
                "remote_paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Danh sách file/thư mục trên Colab cần lưu lên Drive",
                },
                "label": {"type": "string", "description": "Tên thư mục gợi nhớ trên Drive"},
            },
            "required": ["remote_paths"],
            "additionalProperties": False,
        },
    },
    {
        "name": "colab_artifacts",
        "description": "Liệt kê tất cả link Google Drive kết quả đã lưu của API Key hiện tại.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "description": "Số bản ghi tối đa", "default": 30},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "colab_submit",
        "description": "Gửi job chạy treo xuyên đêm trên Colab (VPS tự giữ phiên keepalive, tự lưu notebook/log/checkpoint lên Google Drive 60 TB khi xong, tùy chọn auto_stop).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session": {"type": "string", "description": "Tên phiên Colab đang chạy (bỏ trống nếu chỉ có 1 phiên)"},
                "job_type": {"type": "string", "description": "script | notebook | shell", "default": "script"},
                "local_file": {"type": "string", "description": "Đường dẫn file .py/.ipynb cục bộ"},
                "remote_path": {"type": "string", "description": "Đường dẫn file đã có sẵn trên Colab"},
                "shell_cmd": {"type": "string", "description": "Lệnh bash khi job_type=shell"},
                "save_paths": {"type": "array", "items": {"type": "string"}, "description": "File/thư mục trên Colab cần lưu lên Google Drive"},
                "sync_interval_minutes": {"type": "integer", "description": "Đồng bộ định kỳ mỗi N phút (0 = chỉ lưu lúc xong)", "default": 0},
                "auto_stop": {"type": "boolean", "description": "Tự tắt GPU sau khi lưu Drive thành công", "default": False},
                "label": {"type": "string", "description": "Tên gợi nhớ cho job"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "colab_jobs",
        "description": "Xem danh sách hoặc chi tiết job chạy xuyên đêm kèm link tải Google Drive và log gần nhất.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "description": "Mã job cụ thể (bỏ trống để liệt kê tất cả)"},
                "cancel": {"type": "boolean", "description": "Đặt true để hủy job đang chạy", "default": False},
                "limit": {"type": "integer", "description": "Số job tối đa khi liệt kê", "default": 30},
            },
            "additionalProperties": False,
        },
    },
]


def _dispatch_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    client = ColabHubClient()
    if name == "colab_status":
        return client.me()
    if name == "colab_usage":
        info = client.me()
        k = info.get("key") or {}
        return {
            "ok": True,
            "key_name": k.get("name"),
            "key_id": k.get("key_id"),
            "cu_used": float(k.get("cu_used") or 0.0),
            "cu_limit": k.get("cu_limit"),
            "cu_remaining": k.get("cu_remaining"),
            "allowed_gpus": k.get("allowed_gpus") or [],
            "sessions": info.get("sessions") or [],
        }
    if name == "colab_sessions":
        return {"sessions": client.sessions(include_stopped=bool(args.get("all", False)))}
    if name == "colab_new":
        wait_val = args.get("wait") if args.get("wait") is not None else args.get("wait_seconds")
        return client.create_session(
            session_name=args.get("session_name"),
            gpu=args.get("gpu"),
            tpu=args.get("tpu"),
            high_mem=bool(args.get("high_mem", False)),
            wait_seconds=wait_val,
        )
    if name == "colab_exec":
        sess = client.resolve_session(args.get("session"))
        return client.exec(
            sess,
            str(args["code"]),
            shell=bool(args.get("shell", False)),
            timeout=int(args.get("timeout") or 300),
        )
    if name == "colab_install":
        sess = client.resolve_session(args.get("session"))
        return client.install_packages(
            sess,
            packages=list(args.get("packages") or []),
            requirements_file=args.get("requirements_file"),
            upgrade=bool(args.get("upgrade", False)),
            timeout=int(args.get("timeout") or 600),
        )
    if name == "colab_ls":
        sess = client.resolve_session(args.get("session"))
        return client.ls_files(sess, str(args.get("path") or "/content"))
    if name == "colab_upload":
        sess = client.resolve_session(args.get("session"))
        return client.upload_file(sess, str(args["local_path"]), args.get("remote_path"))
    if name == "colab_download":
        sess = client.resolve_session(args.get("session"))
        remote_path = str(args["remote_path"])
        local_path = args.get("local_path")
        if bool(args.get("direct", False)):
            return client.download_direct(sess, remote_path, local_path)
        try:
            return client.download_file(sess, remote_path, local_path)
        except ColabHubError as exc:
            if exc.status_code == 413:
                return client.download_direct(sess, remote_path, local_path)
            raise
    if name == "colab_rm":
        sess = client.resolve_session(args.get("session"))
        return client.rm_files(sess, list(args.get("paths") or []), recursive=bool(args.get("recursive", False)))
    if name == "colab_keepalive":
        sess = client.resolve_session(args.get("session"))
        return client.keepalive(sess)
    if name == "colab_stop":
        sess = client.resolve_session(args.get("session"))
        return client.stop_session(sess)
    if name == "colab_save":
        sess = client.resolve_session(args.get("session"))
        return client.save_to_drive(sess, list(args.get("remote_paths") or []), label=args.get("label"))
    if name == "colab_artifacts":
        return {"ok": True, "artifacts": client.list_artifacts(limit=int(args.get("limit") or 30))}
    if name == "colab_submit":
        sess = client.resolve_session(args.get("session"))
        return client.submit_job(
            sess,
            job_type=str(args.get("job_type") or "script"),
            label=args.get("label"),
            local_file=args.get("local_file"),
            remote_path=args.get("remote_path"),
            shell_cmd=args.get("shell_cmd"),
            save_paths=list(args.get("save_paths") or []),
            auto_stop=bool(args.get("auto_stop", False)),
            sync_interval_minutes=int(args.get("sync_interval_minutes") or 0),
        )
    if name == "colab_jobs":
        jid = args.get("job_id")
        if jid:
            if bool(args.get("cancel", False)):
                return client.cancel_job(str(jid))
            return client.get_job(str(jid))
        return {"ok": True, "jobs": client.list_jobs(limit=int(args.get("limit") or 30))}
    raise ColabHubError(f"Tool không được hỗ trợ: {name}")


def _send(obj: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def handle_rpc(msg: dict[str, Any]) -> dict[str, Any] | None:
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "colab-cli-hub", "version": __version__},
            },
        }
    if method == "notifications/initialized":
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        tname = str(params.get("name") or "")
        targs = params.get("arguments") or {}
        try:
            res = _dispatch_tool(tname, targs)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(res, indent=2, ensure_ascii=False)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }
    if req_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> int:
    for _stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception:
            continue
        resp = handle_rpc(msg)
        if resp is not None:
            _send(resp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
