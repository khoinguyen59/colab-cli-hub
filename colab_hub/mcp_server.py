"""Zero-dependency MCP Server (JSON-RPC 2.0 over stdio) for AI Agents.

Works out-of-the-box in Antigravity, Claude Code, Cursor, Codex, and Windsurf.
Reads credentials from environment variables ``COLAB_HUB_URL`` / ``COLAB_HUB_KEY``
or from ``~/.colab-hub/config.json`` created by ``colab login``.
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
        "description": "Kiểm tra hạn mức Compute Units (CU), danh sách GPU được phép dùng và các phiên Colab đang chạy của API Key hiện tại.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "colab_list",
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
        "description": "Cấp phát một phiên GPU/TPU Google Colab mới qua Broker (hỗ trợ tự động fallback tài khoản phía sau).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_name": {"type": "string", "description": "Tên phiên dễ nhớ (ví dụ: train-model)"},
                "gpu": {
                    "type": "string",
                    "description": "Loại GPU/TPU: T4, L4, G4, A100, H100, CPU, V5E1, V6E1",
                    "default": "T4",
                },
                "high_mem": {"type": "boolean", "description": "Bật High-RAM nếu hỗ trợ", "default": False},
                "wait_seconds": {"type": "integer", "description": "Thời gian chờ cấp phát tối đa mỗi acc (giây)", "default": 125},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "colab_exec",
        "description": "Chạy code Python hoặc lệnh bash shell (shell=true) trên phiên Google Colab đang hoạt động.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session": {"type": "string", "description": "Tên phiên hoặc session_id"},
                "code": {"type": "string", "description": "Mã Python hoặc lệnh bash cần chạy"},
                "shell": {"type": "boolean", "description": "Đặt true để chạy lệnh bash shell", "default": False},
                "timeout": {"type": "integer", "description": "Timeout (giây, mặc định 300, tối đa 1800)", "default": 300},
            },
            "required": ["session", "code"],
            "additionalProperties": False,
        },
    },
    {
        "name": "colab_push",
        "description": "Đẩy file nhỏ (<= 50 MB) từ máy cục bộ lên Google Colab. Với dataset > 50 MB, dùng colab_exec với gdown hoặc huggingface-cli.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session": {"type": "string", "description": "Tên phiên hoặc session_id"},
                "local_path": {"type": "string", "description": "Đường dẫn file trên máy cục bộ"},
                "remote_path": {"type": "string", "description": "Đường dẫn đích trên Colab (ví dụ: /content/train.py)"},
            },
            "required": ["session", "local_path", "remote_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "colab_pull",
        "description": "Kéo file kết quả từ Colab về máy. Đặt direct=true cho file nặng (> 50 MB) để tải trực tiếp từ Colab không qua VPS.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session": {"type": "string", "description": "Tên phiên hoặc session_id"},
                "remote_path": {"type": "string", "description": "Đường dẫn file trên Colab"},
                "local_path": {"type": "string", "description": "Đường dẫn lưu cục bộ"},
                "direct": {"type": "boolean", "description": "Mở link tải trực tiếp từ Colab (cho checkpoint > 50 MB)", "default": False},
            },
            "required": ["session", "remote_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "colab_keepalive",
        "description": "Giữ sống phiên Google Colab trong quá trình huấn luyện kéo dài.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session": {"type": "string", "description": "Tên phiên hoặc session_id"},
            },
            "required": ["session"],
            "additionalProperties": False,
        },
    },
    {
        "name": "colab_stop",
        "description": "Tắt và giải phóng GPU của phiên Google Colab sau khi hoàn thành (BẮT BUỘC gọi sau khi lưu kết quả để tiết kiệm CU).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session": {"type": "string", "description": "Tên phiên hoặc session_id"},
            },
            "required": ["session"],
            "additionalProperties": False,
        },
    },
]


def _dispatch_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    client = ColabHubClient()
    if name == "colab_status":
        return client.me()
    if name == "colab_list":
        return {"sessions": client.list_sessions(include_stopped=bool(args.get("all", False)))}
    if name == "colab_new":
        return client.create_session(
            session_name=args.get("session_name"),
            gpu=str(args.get("gpu") or "T4"),
            high_mem=bool(args.get("high_mem", False)),
            wait_seconds=int(args.get("wait_seconds") or 125),
        )
    if name == "colab_exec":
        return client.exec(
            str(args["session"]),
            str(args["code"]),
            shell=bool(args.get("shell", False)),
            timeout=int(args.get("timeout") or 300),
        )
    if name == "colab_push":
        return client.push_file(str(args["session"]), str(args["local_path"]), str(args["remote_path"]))
    if name == "colab_pull":
        if bool(args.get("direct", False)):
            return client.pull_direct(str(args["session"]), str(args["remote_path"]), args.get("local_path"))
        return client.pull_file(str(args["session"]), str(args["remote_path"]), args.get("local_path"))
    if name == "colab_keepalive":
        return client.keepalive(str(args["session"]))
    if name == "colab_stop":
        return client.stop_session(str(args["session"]))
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
