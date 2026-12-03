"""Command-line interface (`colab` / `colab-hub`) mirroring google-colab-cli ergonomics."""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from pathlib import Path
from typing import Any

from colab_hub import __version__
from colab_hub.client import ColabHubClient, ColabHubError, DEFAULT_BROKER_URL, clear_config, save_config


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False))


def _fmt_size(num: int) -> str:
    val = float(num)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{num} B"


def cmd_login(args: argparse.Namespace) -> int:
    url = (args.url or DEFAULT_BROKER_URL).strip().rstrip("/")
    key = (args.key or getattr(args, "key_arg", None) or "").strip()
    if not key:
        if sys.stdin.isatty():
            try:
                key = getpass.getpass("Nhập API Key: ").strip()
            except (EOFError, KeyboardInterrupt):
                raise ColabHubError("Đã hủy đăng nhập.")
        else:
            key = sys.stdin.read().strip()
    if not key:
        raise ColabHubError("API Key không được để trống.")

    client = ColabHubClient(base_url=url, api_key=key)
    info = client.me()
    cfg_path = save_config(key, url=url)
    if args.json:
        _print_json({"ok": True, "config_file": str(cfg_path), **info})
        return 0
    k = info.get("key") or {}
    lim = f"{k['cu_limit']:.2f} CU" if k.get("cu_limit") is not None else "Không giới hạn"
    print(f"Đăng nhập thành công! Đã lưu cấu hình tại: {cfg_path}")
    print(f"  Key:                {k.get('name')} ({k.get('key_id')})")
    print(f"  CU đã dùng:         {float(k.get('cu_used') or 0):.2f} / {lim}")
    print(f"  GPU cho phép:       {', '.join(k.get('allowed_gpus') or [])}")
    print(f"  Giới hạn song song: {k.get('max_concurrent')} phiên")
    return 0


def cmd_logout(args: argparse.Namespace) -> int:
    removed = clear_config()
    if args.json:
        _print_json({"ok": True, "removed": removed})
    else:
        print("Đã xóa thông tin đăng nhập cục bộ." if removed else "Chưa có thông tin đăng nhập nào được lưu.")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    client = ColabHubClient(args.url, args.key)
    info = client.me()
    if args.json:
        _print_json(info)
        return 0
    k = info.get("key") or {}
    sessions = info.get("sessions") or []
    lim = f"{k['cu_limit']:.2f} CU (còn {k.get('cu_remaining', 0):.2f} CU)" if k.get("cu_limit") is not None else "Không giới hạn"
    print(f"Key:          {k.get('name')} ({k.get('key_id')})")
    print(f"CU đã dùng:   {float(k.get('cu_used') or 0):.2f} CU | Hạn mức: {lim}")
    print(f"GPU cho phép: {', '.join(k.get('allowed_gpus') or [])}")
    print(f"Phiên đang chạy: {len(sessions)} / {k.get('max_concurrent')}")
    for s in sessions:
        hm = " High-RAM" if s.get("high_mem") else ""
        print(f"  - {s['session_name']} ({s['session_id']}) | {s['gpu']}{hm} | CU: {float(s.get('cu_used') or 0):.2f} | start: {s['started_at']}")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    client = ColabHubClient(args.url, args.key)
    sessions = client.list_sessions(include_stopped=args.all)
    if args.json:
        _print_json({"sessions": sessions})
        return 0
    if not sessions:
        print("Không có phiên Colab nào.")
        return 0
    print(f"{'SESSION':<18} {'ID':<12} {'GPU':<12} {'STATUS':<10} {'CU USED':>9}  STARTED")
    print("-" * 82)
    for s in sessions:
        gpu_lbl = f"{s['gpu']}{'(HM)' if s.get('high_mem') else ''}"
        print(
            f"{s['session_name']:<18} {s['session_id']:<12} {gpu_lbl:<12} "
            f"{s['status']:<10} {float(s.get('cu_used') or 0):>9.2f}  {str(s.get('started_at') or '')[:19]}"
        )
    return 0


def cmd_new(args: argparse.Namespace) -> int:
    client = ColabHubClient(args.url, args.key)
    if not args.json:
        print(f"Đang cấp phát {args.gpu.upper()}{' (High-RAM)' if args.high_mem else ''} qua Broker (có thể mất 5–120s)...", file=sys.stderr)
    sess = client.create_session(
        session_name=args.session,
        gpu=args.gpu,
        high_mem=args.high_mem,
        wait_seconds=args.wait,
    )
    if args.json:
        _print_json(sess)
        return 0
    print(f"Đã cấp phát thành công phiên '{sess['session_name']}' ({sess['session_id']})!")
    print(f"  GPU: {sess['gpu']}{' (High-RAM)' if sess.get('high_mem') else ''} | Thời gian cấp: {sess.get('elapsed_sec', '?')}s")
    print(f"  Chạy lệnh thử: colab run -s {sess['session_name']} \"nvidia-smi\"")
    return 0


def cmd_exec(args: argparse.Namespace, *, force_shell: bool = False) -> int:
    client = ColabHubClient(args.url, args.key)
    is_shell = force_shell or bool(getattr(args, "shell", False))
    file_path = getattr(args, "file", None)

    if file_path:
        code = Path(file_path).read_text(encoding="utf-8")
    elif args.code:
        code = " ".join(args.code)
    elif not sys.stdin.isatty():
        code = sys.stdin.read()
    else:
        raise ColabHubError("Cần truyền mã nguồn/lệnh trực tiếp, qua -f <file>, hoặc pipe từ stdin.")

    res = client.exec(args.session, code, shell=is_shell, timeout=args.timeout)
    if args.json:
        _print_json(res)
        return 0 if res.get("ok") else int(res.get("exit_code") or 1)

    if res.get("stdout"):
        sys.stdout.write(res["stdout"])
        if not res["stdout"].endswith("\n"):
            sys.stdout.write("\n")
    if res.get("stderr"):
        sys.stderr.write(res["stderr"])
        if not res["stderr"].endswith("\n"):
            sys.stderr.write("\n")
    return 0 if res.get("ok") else int(res.get("exit_code") or 1)


def cmd_push(args: argparse.Namespace) -> int:
    client = ColabHubClient(args.url, args.key)
    res = client.push_file(args.session, args.local_path, args.remote_path)
    if args.json:
        _print_json(res)
    else:
        print(f"Đã tải lên {res['remote_path']} ({_fmt_size(res['size_bytes'])})")
    return 0


def cmd_pull(args: argparse.Namespace) -> int:
    client = ColabHubClient(args.url, args.key)
    if args.direct:
        if not args.json:
            print(f"Đang mở link tải trực tiếp từ Colab cho {args.remote_path}...", file=sys.stderr)

        def _prog(done: int, total: int) -> None:
            if args.json:
                return
            if total > 0:
                pct = done * 100.0 / total
                sys.stderr.write(f"\rĐang tải: {_fmt_size(done)} / {_fmt_size(total)} ({pct:5.1f}%)")
            else:
                sys.stderr.write(f"\rĐang tải: {_fmt_size(done)}")
            sys.stderr.flush()

        res = client.pull_direct(
            args.session,
            args.remote_path,
            args.local_path,
            ttl_seconds=args.ttl,
            progress_cb=_prog,
        )
        if not args.json:
            sys.stderr.write("\n")
    else:
        res = client.pull_file(args.session, args.remote_path, args.local_path)

    if args.json:
        _print_json(res)
    else:
        print(f"Đã tải về: {res['local_path']} ({_fmt_size(res['size_bytes'])})")
    return 0


def cmd_keepalive(args: argparse.Namespace) -> int:
    client = ColabHubClient(args.url, args.key)
    res = client.keepalive(args.session)
    if args.json:
        _print_json(res)
    else:
        print(f"Keep-alive {'OK' if res.get('ok') else 'THẤT BẠI'}: {res.get('session_name')} (tunnel={res.get('tun_ok')})")
    return 0 if res.get("ok") else 1


def cmd_stop(args: argparse.Namespace) -> int:
    client = ColabHubClient(args.url, args.key)
    res = client.stop_session(args.session)
    if args.json:
        _print_json(res)
    else:
        print(f"Đã dừng và giải phóng GPU phiên '{res.get('session_name')}' ({res.get('session_id')}).")
        if res.get("warning"):
            print(f"Cảnh báo: {res['warning']}", file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--url", default=argparse.SUPPRESS, help="Ghi đè URL Broker (mặc định đọc từ ~/.colab-hub/config.json hoặc COLAB_HUB_URL)")
    common.add_argument("--key", default=argparse.SUPPRESS, help="Ghi đè API Key (mặc định đọc từ ~/.colab-hub/config.json hoặc COLAB_HUB_KEY)")
    common.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Xuất kết quả dạng JSON chuẩn (tiện cho AI Agent)")

    parser = argparse.ArgumentParser(
        prog="colab",
        description="Colab CLI Hub — Điều khiển Google Colab GPU qua Broker API Key (không cần OAuth JSON).",
    )
    parser.add_argument("--version", action="version", version=f"colab-cli-hub {__version__}")
    parser.add_argument("--url", default=None, help="Ghi đè URL Broker (mặc định đọc từ ~/.colab-hub/config.json hoặc COLAB_HUB_URL)")
    parser.add_argument("--key", default=None, help="Ghi đè API Key (mặc định đọc từ ~/.colab-hub/config.json hoặc COLAB_HUB_KEY)")
    parser.add_argument("--json", action="store_true", default=False, help="Xuất kết quả dạng JSON chuẩn (tiện cho AI Agent)")

    sub = parser.add_subparsers(dest="command", required=True)

    p_login = sub.add_parser("login", help="Đăng nhập bằng API Key (gõ `colab login` rồi nhập Key khi được hỏi)")
    p_login.add_argument("key_arg", nargs="?", default=None, help="API Key tùy chọn (bỏ trống để nhập ẩn an toàn sau khi nhấn Enter)")
    p_login.add_argument("--key", default=None, help="API Key (tùy chọn cho script tự động)")
    p_login.add_argument("--url", default=None, help=argparse.SUPPRESS)
    p_login.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Xuất kết quả dạng JSON chuẩn")
    p_login.set_defaults(func=cmd_login)

    p_logout = sub.add_parser("logout", parents=[common], help="Xóa API Key đã lưu cục bộ")
    p_logout.set_defaults(func=cmd_logout)

    for alias in ("status", "whoami"):
        p_st = sub.add_parser(alias, parents=[common], help="Xem hạn mức CU, GPU được phép và các phiên đang chạy")
        p_st.set_defaults(func=cmd_status)

    p_ls = sub.add_parser("list", parents=[common], help="Liệt kê các phiên Colab của API Key hiện tại")
    p_ls.add_argument("--all", action="store_true", help="Hiển thị cả các phiên đã dừng")
    p_ls.set_defaults(func=cmd_list)

    p_new = sub.add_parser("new", parents=[common], help="Tạo phiên GPU/TPU Colab mới")
    p_new.add_argument("-s", "--session", default=None, help="Tên phiên (ví dụ: train1)")
    p_new.add_argument("-g", "--gpu", default="T4", help="Loại GPU/TPU: T4, L4, G4, A100, H100, CPU, V5E1, V6E1")
    p_new.add_argument("--high-mem", action="store_true", help="Yêu cầu High-RAM (nếu hỗ trợ)")
    p_new.add_argument("--wait", type=int, default=125, help="Thời gian chờ cấp phát tối đa mỗi acc trong pool (giây)")
    p_new.set_defaults(func=cmd_new)

    p_exec = sub.add_parser("exec", parents=[common], help="Thực thi mã Python (hoặc shell với --shell) trên phiên Colab")
    p_exec.add_argument("-s", "--session", required=True, help="Tên phiên hoặc session_id")
    p_exec.add_argument("-f", "--file", default=None, help="Đường dẫn file script cục bộ")
    p_exec.add_argument("--shell", action="store_true", help="Chạy như lệnh bash shell thay vì Python")
    p_exec.add_argument("--timeout", type=int, default=300, help="Timeout thực thi (giây, tối đa 1800)")
    p_exec.add_argument("code", nargs="*", help="Đoạn mã/lệnh cần chạy")
    p_exec.set_defaults(func=lambda a: cmd_exec(a, force_shell=False))

    p_run = sub.add_parser("run", parents=[common], help="Chạy nhanh lệnh bash shell trên Colab (tương đương exec --shell)")
    p_run.add_argument("-s", "--session", required=True, help="Tên phiên hoặc session_id")
    p_run.add_argument("--timeout", type=int, default=300, help="Timeout thực thi (giây)")
    p_run.add_argument("code", nargs="+", help="Lệnh bash cần chạy (ví dụ: \"nvidia-smi\")")
    p_run.set_defaults(func=lambda a: cmd_exec(a, force_shell=True))

    p_push = sub.add_parser("push", parents=[common], help="Đẩy file nhỏ (<= 50 MB) từ máy cục bộ lên Colab")
    p_push.add_argument("-s", "--session", required=True, help="Tên phiên hoặc session_id")
    p_push.add_argument("local_path", help="File nguồn trên máy cục bộ")
    p_push.add_argument("remote_path", help="Đường dẫn đích trên Colab (ví dụ: /content/train.py)")
    p_push.set_defaults(func=cmd_push)

    p_pull = sub.add_parser("pull", parents=[common], help="Kéo file kết quả từ Colab về máy (dùng --direct cho file > 50 MB)")
    p_pull.add_argument("-s", "--session", required=True, help="Tên phiên hoặc session_id")
    p_pull.add_argument("remote_path", help="File nguồn trên Colab (ví dụ: /content/metrics.json)")
    p_pull.add_argument("local_path", nargs="?", default=None, help="Đường dẫn lưu cục bộ")
    p_pull.add_argument("--direct", action="store_true", help="Mở link tải trực tiếp từ Colab cho file nặng (> 50 MB, không qua VPS)")
    p_pull.add_argument("--ttl", type=int, default=900, help="Thời hạn link tải trực tiếp (giây, mặc định 900)")
    p_pull.set_defaults(func=cmd_pull)

    p_ka = sub.add_parser("keepalive", parents=[common], help="Giữ sống phiên Colab đang chạy")
    p_ka.add_argument("-s", "--session", required=True, help="Tên phiên hoặc session_id")
    p_ka.set_defaults(func=cmd_keepalive)

    for alias in ("stop", "unassign"):
        p_stop = sub.add_parser(alias, parents=[common], help="Tắt và giải phóng GPU phiên Colab của bạn")
        p_stop.add_argument("-s", "--session", required=True, help="Tên phiên hoặc session_id")
        p_stop.set_defaults(func=cmd_stop)

    return parser


def main(argv: list[str] | None = None) -> int:
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ColabHubError as exc:
        if getattr(args, "json", False):
            _print_json({"ok": False, "error": exc.message, "status_code": exc.status_code})
        else:
            print(f"[LỖI] {exc.message}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nĐã hủy thao tác.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
