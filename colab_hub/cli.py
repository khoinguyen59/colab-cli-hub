"""Command-line interface (`colab` / `colab-hub`) matching official `google-colab-cli`."""

from __future__ import annotations

import argparse
import codeop
import getpass
import json
import os
import secrets
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from colab_hub import __version__
from colab_hub.client import (
    DEFAULT_BROKER_URL,
    SCARCE_GPUS,
    ColabHubClient,
    ColabHubError,
    clear_config,
    parse_wait_seconds,
    save_config,
)


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False))


def _fmt_size(num: int) -> str:
    val = float(num)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{num} B"


def _fmt_duration(seconds: int | float) -> str:
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"{sec}s"
    mins, rem = divmod(sec, 60)
    if mins < 60:
        return f"{mins}m{rem:02d}s" if rem else f"{mins}m"
    hrs, mins = divmod(mins, 60)
    return f"{hrs}h{mins:02d}m"


def _emit_exec_streams(res: dict[str, Any]) -> None:
    if res.get("stdout"):
        sys.stdout.write(res["stdout"])
        if not res["stdout"].endswith("\n"):
            sys.stdout.write("\n")
    if res.get("stderr"):
        sys.stderr.write(res["stderr"])
        if not res["stderr"].endswith("\n"):
            sys.stderr.write("\n")


def _make_progress_cb(is_json: bool):
    def _prog(done: int, total: int) -> None:
        if is_json:
            return
        if total > 0:
            pct = done * 100.0 / total
            sys.stderr.write(f"\rĐang tải: {_fmt_size(done)} / {_fmt_size(total)} ({pct:5.1f}%)")
        else:
            sys.stderr.write(f"\rĐang tải: {_fmt_size(done)}")
        sys.stderr.flush()

    return _prog


def _make_alloc_progress_cb(accel: str, is_json: bool):
    def _on_progress(job: dict[str, Any]) -> None:
        if is_json:
            return
        elapsed = int(float(job.get("elapsed_sec") or 0))
        total = int(job.get("wait_seconds") or 0)
        em, es = divmod(elapsed, 60)
        tm, ts = divmod(total, 60)
        racing = int(job.get("racing_total") or 1)
        attempts = int(job.get("attempts_total") or 0)
        sc = job.get("status_counts") or {}
        st_txt = ", ".join(f"{k} x{v}" for k, v in sc.items()) if sc else "đang kết nối"
        print(
            f"[{em:02d}:{es:02d} / {tm:02d}:{ts:02d}] Đang đua song song {racing} acc cho {accel} "
            f"({attempts} lượt: {st_txt}) - nhấn Ctrl+C để hủy",
            file=sys.stderr,
        )

    return _on_progress


# -------------------- Account & Broker Commands --------------------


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
    cfg_path = save_config(key, url=client.base_url)
    if args.json:
        _print_json({"ok": True, "config_file": str(cfg_path), **info})
        return 0
    k = info.get("key") or {}
    lim = f"{k['cu_limit']:.2f} CU" if k.get("cu_limit") is not None else "Không giới hạn"
    print(f"Đăng nhập thành công! Đã lưu cấu hình tại: {cfg_path}")
    print(f"  Key:                {k.get('name')} ({k.get('key_id')})")
    print(f"  CU đã dùng:         {float(k.get('cu_used') or 0):.2f} / {lim}")
    print(f"  GPU/TPU cho phép:   {', '.join(k.get('allowed_gpus') or [])}")
    print(f"  Giới hạn song song: {k.get('max_concurrent')} phiên")
    return 0


def cmd_logout(args: argparse.Namespace) -> int:
    removed = clear_config()
    if args.json:
        _print_json({"ok": True, "removed": removed})
    else:
        print("Đã xóa thông tin đăng nhập cục bộ." if removed else "Chưa có thông tin đăng nhập nào được lưu.")
    return 0


def cmd_version(args: argparse.Namespace) -> int:
    if args.json:
        _print_json({"version": __version__, "package": "colab-cli-hub"})
    else:
        print(f"colab-cli-hub {__version__}")
    return 0


# -------------------- Session Management --------------------


def cmd_status(args: argparse.Namespace) -> int:
    client = ColabHubClient(args.url, args.key)
    info = client.me()
    k = info.get("key") or {}
    sessions = info.get("sessions") or []

    if args.session:
        target = args.session.strip()
        matched = next(
            (s for s in sessions if s.get("session_name") == target or s.get("session_id") == target),
            None,
        )
        if matched is None:
            all_sess = client.sessions(include_stopped=True)
            matched = next(
                (s for s in all_sess if s.get("session_name") == target or s.get("session_id") == target),
                None,
            )
        if matched is None:
            raise ColabHubError(f"Không tìm thấy phiên '{target}'.", status_code=404)
        if args.json:
            _print_json({"ok": True, "session": matched, "key": k})
            return 0
        hm = " (High-RAM)" if matched.get("high_mem") else ""
        print(f"Phiên:       {matched['session_name']} ({matched['session_id']})")
        print(f"Trạng thái:  {matched['status']}")
        print(f"GPU/TPU:     {matched['gpu']}{hm}")
        print(f"CU đã dùng:  {float(matched.get('cu_used') or 0):.2f} CU")
        print(f"Bắt đầu:     {matched.get('started_at')}")
        if matched.get("stopped_at"):
            print(f"Đã dừng:     {matched.get('stopped_at')}")
        return 0

    if args.json:
        _print_json(info)
        return 0
    lim = (
        f"{k['cu_limit']:.2f} CU (còn {k.get('cu_remaining', 0):.2f} CU)"
        if k.get("cu_limit") is not None
        else "Không giới hạn"
    )
    print(f"Key:              {k.get('name')} ({k.get('key_id')})")
    print(f"CU đã dùng:       {float(k.get('cu_used') or 0):.2f} CU | Hạn mức: {lim}")
    print(f"GPU/TPU cho phép: {', '.join(k.get('allowed_gpus') or [])}")
    print(f"Phiên đang chạy:  {len(sessions)} / {k.get('max_concurrent')}")
    for s in sessions:
        hm = " High-RAM" if s.get("high_mem") else ""
        print(
            f"  - {s['session_name']} ({s['session_id']}) | {s['gpu']}{hm} "
            f"| CU: {float(s.get('cu_used') or 0):.2f} | start: {s['started_at']}"
        )
    return 0


def cmd_usage(args: argparse.Namespace) -> int:
    client = ColabHubClient(args.url, args.key)
    info = client.me()
    k = info.get("key") or {}
    sessions = info.get("sessions") or []
    payload = {
        "ok": True,
        "key_name": k.get("name"),
        "key_id": k.get("key_id"),
        "cu_used": float(k.get("cu_used") or 0.0),
        "cu_limit": k.get("cu_limit"),
        "cu_remaining": k.get("cu_remaining"),
        "allowed_gpus": k.get("allowed_gpus") or [],
        "active_sessions": len(sessions),
        "max_concurrent": k.get("max_concurrent"),
        "sessions": sessions,
    }
    if args.json:
        _print_json(payload)
        return 0
    print(f"Key:              {payload['key_name']} ({payload['key_id']})")
    print(f"CU đã sử dụng:    {payload['cu_used']:.2f} CU")
    if payload["cu_limit"] is not None:
        print(f"Hạn mức tối đa:   {float(payload['cu_limit']):.2f} CU")
        print(f"CU còn lại:       {float(payload['cu_remaining'] or 0):.2f} CU")
    else:
        print("Hạn mức tối đa:   Không giới hạn")
    print(f"GPU/TPU cấp phép: {', '.join(payload['allowed_gpus'])}")
    print(f"Phiên hoạt động:  {payload['active_sessions']} / {payload['max_concurrent']}")
    for s in sessions:
        print(f"  - {s['session_name']} ({s['gpu']}): {float(s.get('cu_used') or 0):.2f} CU")
    return 0


def cmd_sessions(args: argparse.Namespace) -> int:
    client = ColabHubClient(args.url, args.key)
    sessions = client.sessions(include_stopped=args.all)
    if args.json:
        _print_json({"sessions": sessions})
        return 0
    if not sessions:
        print("Không có phiên Colab nào.")
        return 0
    print(f"{'SESSION':<18} {'ID':<12} {'GPU/TPU':<12} {'STATUS':<10} {'CU USED':>9}  STARTED")
    print("-" * 82)
    for s in sessions:
        gpu_lbl = f"{s['gpu']}{'(HM)' if s.get('high_mem') else ''}"
        print(
            f"{s['session_name']:<18} {s['session_id']:<12} {gpu_lbl:<12} "
            f"{s['status']:<10} {float(s.get('cu_used') or 0):>9.2f}  {str(s.get('started_at') or '')[:19]}"
        )
    return 0


def cmd_new(args: argparse.Namespace) -> int:
    if args.gpu and args.tpu:
        raise ColabHubError("Không thể chọn đồng thời cả `--gpu` và `--tpu`.")
    accel = (args.gpu or args.tpu or "CPU").strip().upper()
    wait_sec = parse_wait_seconds(args.wait, accel)
    client = ColabHubClient(args.url, args.key)
    if not args.json:
        hint = " (mặc định treo chờ 10 phút cho GPU khan hiếm)" if (args.wait is None and accel in SCARCE_GPUS) else ""
        print(
            f"Đang cấp phát {accel}{' (High-RAM)' if args.high_mem else ''} "
            f"- chờ tối đa {_fmt_duration(wait_sec)}{hint}...",
            file=sys.stderr,
        )
    sess = client.create_session(
        session_name=args.session,
        gpu=args.gpu,
        tpu=args.tpu,
        high_mem=args.high_mem,
        wait_seconds=wait_sec,
        progress_cb=_make_alloc_progress_cb(accel, args.json),
    )
    if args.json:
        _print_json(sess)
        return 0
    elapsed = sess.get("total_elapsed_sec", sess.get("elapsed_sec", "?"))
    print(f"Đã cấp phát thành công phiên '{sess['session_name']}' ({sess['session_id']})!")
    print(
        f"  Tài nguyên: {sess['gpu']}{' (High-RAM)' if sess.get('high_mem') else ''} "
        f"| Thời gian cấp: {elapsed}s"
    )
    print(f"  Chạy thử:   colab exec -s {sess['session_name']} --shell \"nvidia-smi\"")
    return 0


def cmd_keepalive(args: argparse.Namespace) -> int:
    client = ColabHubClient(args.url, args.key)
    sess_ref = client.resolve_session(args.session)
    res = client.keepalive(sess_ref)
    if args.json:
        _print_json(res)
    else:
        print(
            f"Keep-alive {'OK' if res.get('ok') else 'THẤT BẠI'}: "
            f"{res.get('session_name')} (tunnel={res.get('tun_ok')})"
        )
    return 0 if res.get("ok") else 1


def cmd_stop(args: argparse.Namespace) -> int:
    client = ColabHubClient(args.url, args.key)
    sess_ref = client.resolve_session(args.session)
    res = client.stop_session(sess_ref)
    if args.json:
        _print_json(res)
    else:
        print(f"Đã dừng và giải phóng GPU phiên '{res.get('session_name')}' ({res.get('session_id')}).")
        if res.get("warning"):
            print(f"Cảnh báo: {res['warning']}", file=sys.stderr)
    return 0


# -------------------- Execution (exec / run / repl / install) --------------------


def cmd_exec(args: argparse.Namespace) -> int:
    client = ColabHubClient(args.url, args.key)
    sess_ref = client.resolve_session(args.session)
    is_shell = bool(args.shell)
    file_path = args.file

    if file_path and not is_shell and str(file_path).lower().endswith(".ipynb"):
        if not args.json:
            print(f"Đang tải lên và thực thi notebook '{file_path}' trên phiên '{sess_ref}'...", file=sys.stderr)
        res = client.exec_notebook(
            sess_ref,
            file_path,
            output_ipynb=args.output,
            output_image=args.output_image,
            timeout=args.timeout,
            progress_cb=_make_progress_cb(args.json),
        )
        if args.json:
            _print_json(res)
            return 0 if res.get("ok") else int(res.get("exit_code") or 1)
        _emit_exec_streams(res)
        if res.get("ok"):
            if res.get("local_output"):
                print(f"[OK] Đã tải file notebook kết quả về: {res['local_output']}", file=sys.stderr)
            else:
                print(
                    f"[OK] Notebook đã chạy xong trên Colab tại {res['remote_output']} "
                    f"(dùng `--output ket_qua.ipynb` hoặc `colab download -s {sess_ref} {res['remote_output']}` để tải về).",
                    file=sys.stderr,
                )
            for img in res.get("output_images") or []:
                print(f"[OK] Đã lưu ảnh biểu đồ: {img}", file=sys.stderr)
        return 0 if res.get("ok") else int(res.get("exit_code") or 1)

    if file_path:
        lp = Path(file_path)
        if not lp.is_file():
            raise ColabHubError(f"Không tìm thấy file cục bộ: '{lp}'")
        code = lp.read_text(encoding="utf-8-sig")
    elif args.code:
        code = " ".join(args.code)
    elif not sys.stdin.isatty():
        code = sys.stdin.read()
    else:
        raise ColabHubError("Cần truyền mã nguồn/lệnh trực tiếp, qua `-f <file>`, hoặc pipe từ stdin.")

    res = client.exec(sess_ref, code, shell=is_shell, timeout=args.timeout)
    if args.json:
        _print_json(res)
        return 0 if res.get("ok") else int(res.get("exit_code") or 1)
    _emit_exec_streams(res)
    return 0 if res.get("ok") else int(res.get("exit_code") or 1)


def _extract_notebook_trailing_flags(
    args: argparse.Namespace, extra: list[str]
) -> list[str]:
    """Allow `--output`, `--output-image`, `--keep`, `--json` after `<file.ipynb>` in `colab run`."""
    remaining: list[str] = []
    i = 0
    while i < len(extra):
        tok = extra[i]
        if tok in ("-o", "--output") and i + 1 < len(extra):
            args.output = extra[i + 1]
            i += 2
        elif tok == "--output-image" and i + 1 < len(extra):
            args.output_image = extra[i + 1]
            i += 2
        elif tok == "--keep":
            args.keep = True
            i += 1
        elif tok == "--json":
            args.json = True
            i += 1
        else:
            remaining.append(tok)
            i += 1
    return remaining


def cmd_run(args: argparse.Namespace) -> int:
    if args.gpu and args.tpu:
        raise ColabHubError("Không thể chọn đồng thời cả `--gpu` và `--tpu`.")

    script_path = Path(args.file)
    if not script_path.is_file():
        raise ColabHubError(f"Không tìm thấy file cục bộ: '{script_path}'")

    script_args = list(args.script_args or [])
    if script_args and script_args[0] == "--":
        script_args = script_args[1:]

    is_ipynb = script_path.suffix.lower() == ".ipynb"
    if is_ipynb and script_args:
        script_args = _extract_notebook_trailing_flags(args, script_args)

    accel = (args.gpu or args.tpu or "CPU").strip().upper()
    wait_sec = parse_wait_seconds(args.wait, accel)
    sess_name = args.session or f"run-{secrets.token_hex(3)}"
    client = ColabHubClient(args.url, args.key)

    if not args.json:
        print(
            f"Đang cấp phát phiên tạm '{sess_name}' ({accel}, chờ tối đa {_fmt_duration(wait_sec)})...",
            file=sys.stderr,
        )
    sess = client.create_session(
        session_name=sess_name,
        gpu=args.gpu,
        tpu=args.tpu,
        high_mem=args.high_mem,
        wait_seconds=wait_sec,
        progress_cb=_make_alloc_progress_cb(accel, args.json),
    )
    sess_id = str(sess["session_id"])
    created_name = str(sess["session_name"])
    stopped = False
    stop_warning: str | None = None

    try:
        if is_ipynb:
            if not args.json:
                print(f"Đang chạy notebook '{script_path.name}' trên '{created_name}'...", file=sys.stderr)
            res = client.exec_notebook(
                sess_id,
                script_path,
                output_ipynb=args.output,
                output_image=args.output_image,
                timeout=args.timeout,
                progress_cb=_make_progress_cb(args.json),
            )
        else:
            remote_script = f"/content/{script_path.name}"
            client.upload_file(sess_id, script_path, remote_script)
            runner_bin = "bash" if script_path.suffix.lower() == ".sh" else "python3"
            cmd_parts = [runner_bin, remote_script, *script_args]
            shell_cmd = " ".join(shlex.quote(p) for p in cmd_parts)
            if not args.json:
                print(f"Đang chạy `{script_path.name}` trên '{created_name}'...", file=sys.stderr)
            res = client.exec(sess_id, shell_cmd, shell=True, timeout=args.timeout)
    finally:
        if not args.keep:
            try:
                stop_res = client.stop_session(sess_id)
                stopped = True
                stop_warning = stop_res.get("warning")
            except Exception as exc:
                stop_warning = f"Không tự dừng được phiên '{created_name}': {exc}"

    if args.json:
        _print_json(
            {
                **res,
                "session": sess,
                "kept": bool(args.keep),
                "stopped": stopped,
                "stop_warning": stop_warning,
            }
        )
        return 0 if res.get("ok") else int(res.get("exit_code") or 1)

    _emit_exec_streams(res)
    if is_ipynb and res.get("ok"):
        if res.get("local_output"):
            print(f"[OK] Đã tải file notebook kết quả về: {res['local_output']}", file=sys.stderr)
        elif args.keep:
            print(f"[OK] Notebook kết quả trên Colab: {res['remote_output']}", file=sys.stderr)
        for img in res.get("output_images") or []:
            print(f"[OK] Đã lưu ảnh biểu đồ: {img}", file=sys.stderr)

    if args.keep:
        print(
            f"[GIỮ PHIÊN] Phiên '{created_name}' vẫn đang mở. Nhớ chạy `colab stop -s {created_name}` khi xong.",
            file=sys.stderr,
        )
    elif stopped:
        print(f"[ĐÃ TẮT] Đã tự động giải phóng phiên tạm '{created_name}'.", file=sys.stderr)
    if stop_warning:
        print(f"Cảnh báo: {stop_warning}", file=sys.stderr)
    return 0 if res.get("ok") else int(res.get("exit_code") or 1)


def cmd_repl(args: argparse.Namespace) -> int:
    client = ColabHubClient(args.url, args.key)
    sess_ref = client.resolve_session(args.session)

    if not sys.stdin.isatty():
        code = sys.stdin.read()
        if not code.strip():
            return 0
        res = client.exec(sess_ref, code, shell=False, timeout=args.timeout)
        if args.json:
            _print_json(res)
        else:
            _emit_exec_streams(res)
        return 0 if res.get("ok") else int(res.get("exit_code") or 1)

    print(f"Colab Python REPL - phiên '{sess_ref}' (gõ exit() hoặc Ctrl+D để thoát).")
    buf: list[str] = []
    while True:
        prompt = "... " if buf else ">>> "
        try:
            line = input(prompt)
        except EOFError:
            print()
            break
        except KeyboardInterrupt:
            print()
            buf.clear()
            continue

        stripped = line.strip()
        if not buf:
            if not stripped:
                continue
            if stripped in ("exit", "exit()", "quit", "quit()"):
                break
            if stripped.startswith(("!", "%")):
                res = client.exec(sess_ref, line, shell=False, timeout=args.timeout)
                _emit_exec_streams(res)
                continue

        buf.append(line)
        source = "\n".join(buf)
        try:
            compiled = codeop.compile_command(source, "<colab-repl>", "exec")
        except (SyntaxError, OverflowError, ValueError):
            compiled = True

        if compiled is None:
            continue

        buf.clear()
        try:
            res = client.exec(sess_ref, source, shell=False, timeout=args.timeout)
            _emit_exec_streams(res)
        except ColabHubError as exc:
            print(f"[LỖI] {exc.message}", file=sys.stderr)
    return 0


def cmd_install(args: argparse.Namespace) -> int:
    client = ColabHubClient(args.url, args.key)
    sess_ref = client.resolve_session(args.session)
    if not args.json:
        desc = ", ".join(args.packages) if args.packages else str(args.requirements)
        print(f"Đang cài đặt thư viện ({desc}) trên phiên '{sess_ref}'...", file=sys.stderr)
    res = client.install_packages(
        sess_ref,
        packages=args.packages,
        requirements_file=args.requirements,
        upgrade=args.upgrade,
        timeout=args.timeout,
    )
    if args.json:
        _print_json(res)
        return 0 if res.get("ok") else int(res.get("exit_code") or 1)
    _emit_exec_streams(res)
    return 0 if res.get("ok") else int(res.get("exit_code") or 1)


# -------------------- File Operations (ls / upload / download / rm / edit) --------------------


def cmd_ls(args: argparse.Namespace) -> int:
    client = ColabHubClient(args.url, args.key)
    sess_ref = client.resolve_session(args.session)
    res = client.ls_files(sess_ref, args.path or "/content")
    if args.json:
        _print_json(res)
        return 0
    entries = res.get("entries") or []
    if not entries:
        print(f"(Thư mục trống: {res.get('path')})")
        return 0
    print(f"{'TYPE':<6} {'SIZE':>10}  {'MODIFIED (UTC)':<19}  NAME")
    print("-" * 64)
    for e in entries:
        t = "DIR" if e.get("type") == "dir" else "FILE"
        sz = "-" if t == "DIR" else _fmt_size(int(e.get("size") or 0))
        name = f"{e['name']}/" if t == "DIR" else e["name"]
        print(f"{t:<6} {sz:>10}  {str(e.get('mtime') or ''):<19}  {name}")
    return 0


def cmd_upload(args: argparse.Namespace) -> int:
    client = ColabHubClient(args.url, args.key)
    sess_ref = client.resolve_session(args.session)
    res = client.upload_file(sess_ref, args.local_path, args.remote_path)
    if args.json:
        _print_json(res)
    else:
        print(f"Đã tải lên {res['remote_path']} ({_fmt_size(res['size_bytes'])})")
    return 0


def cmd_download(args: argparse.Namespace) -> int:
    client = ColabHubClient(args.url, args.key)
    sess_ref = client.resolve_session(args.session)

    def _run_direct() -> dict[str, Any]:
        if not args.json:
            print(f"Đang mở link tải trực tiếp từ Colab cho {args.remote_path}...", file=sys.stderr)
        out = client.download_direct(
            sess_ref,
            args.remote_path,
            args.local_path,
            ttl_seconds=args.ttl,
            progress_cb=_make_progress_cb(args.json),
        )
        if not args.json:
            sys.stderr.write("\n")
        return out

    if args.direct:
        res = _run_direct()
    else:
        try:
            res = client.download_file(sess_ref, args.remote_path, args.local_path)
        except ColabHubError as exc:
            if exc.status_code == 413:
                if not args.json:
                    print("File > 50 MB - tự động chuyển sang chế độ tải trực tiếp (--direct)...", file=sys.stderr)
                res = _run_direct()
            else:
                raise

    if args.json:
        _print_json(res)
    else:
        print(f"Đã tải về: {res['local_path']} ({_fmt_size(res['size_bytes'])})")
    return 0


def cmd_rm(args: argparse.Namespace) -> int:
    client = ColabHubClient(args.url, args.key)
    sess_ref = client.resolve_session(args.session)
    res = client.rm_files(sess_ref, args.paths, recursive=args.recursive)
    if args.json:
        _print_json(res)
    else:
        for p in res.get("removed") or []:
            print(f"Đã xóa: {p}")
    return 0


def cmd_edit(args: argparse.Namespace) -> int:
    client = ColabHubClient(args.url, args.key)
    sess_ref = client.resolve_session(args.session)
    remote = args.remote_path.strip()
    if not remote.startswith("/"):
        remote = f"/content/{remote}"

    suffix = Path(remote).suffix or ".txt"
    editor = os.environ.get("VISUAL") or os.environ.get("EDITOR") or ("notepad" if os.name == "nt" else "vi")
    editor_cmd = shlex.split(editor) if os.name != "nt" else [editor]

    with tempfile.TemporaryDirectory(prefix="colab-edit-") as tmpdir:
        local_tmp = Path(tmpdir) / (Path(remote).name or f"edit{suffix}")
        existed_before = True
        try:
            client.download_file(sess_ref, remote, local_tmp)
            before = local_tmp.read_bytes()
        except ColabHubError as exc:
            if exc.status_code == 404:
                existed_before = False
                local_tmp.write_bytes(b"")
                before = b""
            else:
                raise

        proc = subprocess.run([*editor_cmd, str(local_tmp)])
        if proc.returncode != 0:
            raise ColabHubError(f"Trình soạn thảo '{editor}' thoát với mã lỗi {proc.returncode}.")

        after = local_tmp.read_bytes()
        if after == before and existed_before:
            if args.json:
                _print_json({"ok": True, "changed": False, "remote_path": remote})
            else:
                print(f"Không có thay đổi nào cho {remote}.")
            return 0

        res = client.upload_file(sess_ref, local_tmp, remote)
        if args.json:
            _print_json({"ok": True, "changed": True, **res})
        else:
            print(f"Đã lưu thay đổi lên {res['remote_path']} ({_fmt_size(res['size_bytes'])})")
        return 0


# -------------------- 60 TB Google Drive Save & Overnight Background Jobs --------------------


def cmd_save(args: argparse.Namespace) -> int:
    client = ColabHubClient(args.url, args.key)
    sess_ref = client.resolve_session(args.session)
    if not args.json:
        print(
            f"Đang đẩy trực tiếp từ Colab ({sess_ref}) lên Google Drive 60 TB (không qua đĩa VPS)...",
            file=sys.stderr,
        )
    res = client.save_to_drive(sess_ref, args.paths, label=args.label)
    if args.json:
        _print_json(res)
        return 0
    print(f"Đã lưu thành công lên Google Drive (Artifact: {res.get('artifact_id')})!")
    print(f"  Link thư mục công khai: {res.get('folder_url')}")
    print(f"  Tổng dung lượng:        {_fmt_size(int(res.get('total_bytes') or 0))} ({res.get('file_count', 0)} file)")
    for f in res.get("files") or []:
        print(f"  - {f.get('name')} ({_fmt_size(int(f.get('size_bytes') or 0))}): {f.get('view_url')}")
    for w in res.get("warnings") or []:
        print(f"  [Cảnh báo] {w}", file=sys.stderr)
    return 0


def cmd_artifacts(args: argparse.Namespace) -> int:
    client = ColabHubClient(args.url, args.key)
    items = client.list_artifacts(limit=args.limit)
    if args.json:
        _print_json({"ok": True, "artifacts": items})
        return 0
    if not items:
        print("Chưa có kết quả nào được lưu lên Google Drive.")
        return 0
    for it in items:
        print(
            f"- [{it['artifact_id']}] {it['label']} | {it['file_count']} file "
            f"({_fmt_size(int(it.get('total_bytes') or 0))}) | {str(it.get('created_at') or '')[:19]}"
        )
        print(f"  Folder: {it.get('folder_url')}")
        for f in (it.get("files") or [])[:5]:
            print(f"    * {f.get('name')} ({_fmt_size(int(f.get('size_bytes') or 0))}): {f.get('view_url')}")
    return 0


def cmd_submit(args: argparse.Namespace) -> int:
    if args.gpu and args.tpu:
        raise ColabHubError("Không thể chọn đồng thời cả `--gpu` và `--tpu`.")

    client = ColabHubClient(args.url, args.key)

    # Determine job_type and inputs
    if args.shell:
        job_type = "shell"
        local_file = None
        remote_path = None
        shell_cmd = args.shell
    elif args.file:
        lp = Path(args.file)
        if not lp.is_file():
            raise ColabHubError(f"Không tìm thấy file cục bộ: '{lp}'")
        job_type = "notebook" if lp.suffix.lower() == ".ipynb" else "script"
        local_file = lp
        remote_path = None
        shell_cmd = None
    elif args.remote_file:
        job_type = "notebook" if args.remote_file.lower().endswith(".ipynb") else "script"
        local_file = None
        remote_path = args.remote_file
        shell_cmd = None
    else:
        raise ColabHubError("Cần chỉ định `-f <file.py|.ipynb>`, `--remote-file <path>`, hoặc `--shell <cmd>`.")

    # Allocate a fresh GPU session if --gpu or --tpu was requested and session does not exist yet
    if args.gpu or args.tpu:
        accel = (args.gpu or args.tpu or "CPU").strip().upper()
        wait_sec = parse_wait_seconds(args.wait, accel)
        sname = args.session or f"job-{secrets.token_hex(3)}"
        if not args.json:
            print(f"Đang cấp phát {accel} cho job chạy xuyên đêm '{sname}' (chờ tối đa {_fmt_duration(wait_sec)})...", file=sys.stderr)
        sess = client.create_session(
            session_name=sname,
            gpu=args.gpu,
            tpu=args.tpu,
            high_mem=args.high_mem,
            wait_seconds=wait_sec,
            progress_cb=_make_alloc_progress_cb(accel, args.json),
        )
        sess_ref = str(sess["session_name"])
    else:
        sess_ref = client.resolve_session(args.session)

    extra_args = list(args.script_args or [])
    if extra_args and extra_args[0] == "--":
        extra_args = extra_args[1:]

    job = client.submit_job(
        sess_ref,
        job_type=job_type,
        label=args.label,
        local_file=local_file,
        remote_path=remote_path,
        shell_cmd=shell_cmd,
        save_paths=args.save or [],
        auto_stop=args.auto_stop,
        sync_interval_minutes=args.sync_every,
        script_args=extra_args,
    )
    if args.json:
        _print_json({"ok": True, "job": job})
        return 0
    print(f"Đã gửi job chạy xuyên đêm thành công! Bạn có thể tắt máy tính đi ngủ.")
    print(f"  Job ID:       {job['job_id']}")
    print(f"  Phiên Colab:  {job['session_name']} ({job.get('gpu')})")
    print(f"  Loại job:     {job['job_type']} ({job['label']})")
    print(f"  Auto-stop:    {'Có (tự tắt GPU sau khi lưu Drive xong)' if job.get('auto_stop') else 'Không'}")
    if job.get("sync_interval_minutes"):
        print(f"  Đồng bộ định kỳ: mỗi {job['sync_interval_minutes']} phút lên Google Drive")
    if job.get("folder_url"):
        print(f"  Link Google Drive (sẽ tự đẩy kết quả vào đây): {job['folder_url']}")
    print(f"  Kiểm tra lại khi mở máy: colab jobs {job['job_id']}")
    return 0


def cmd_jobs(args: argparse.Namespace) -> int:
    client = ColabHubClient(args.url, args.key)
    if args.job_id:
        if args.cancel:
            job = client.cancel_job(args.job_id)
            if args.json:
                _print_json({"ok": True, "job": job})
            else:
                print(f"Đã dừng job '{job['job_id']}' (trạng thái: {job['status']}).")
            return 0
        job = client.get_job(args.job_id)
        if args.json:
            _print_json({"ok": True, "job": job})
            return 0
        print(f"Job ID:       {job['job_id']} ({job['status']})")
        print(f"Tên:          {job['label']} ({job['job_type']})")
        print(f"Phiên:        {job['session_name']} ({job.get('gpu')}) | Auto-stop: {'Có' if job.get('auto_stop') else 'Không'}")
        print(f"Bắt đầu:      {job.get('started_at')}")
        if job.get("finished_at"):
            print(f"Kết thúc:     {job.get('finished_at')} (exit_code={job.get('exit_code')})")
        if job.get("folder_url"):
            print(f"Link Drive:   {job['folder_url']}")
        if job.get("error"):
            print(f"Ghi chú/Lỗi:  {job['error']}")
        art = job.get("artifact") or {}
        files = art.get("files") or []
        if files:
            print("File đã lưu trên Google Drive:")
            for f in files:
                print(f"  - {f.get('name')} ({_fmt_size(int(f.get('size_bytes') or 0))}): {f.get('view_url')}")
        if job.get("log_tail"):
            print("\n--- Log gần nhất ---")
            print(job["log_tail"])
        return 0

    jobs = client.list_jobs(limit=args.limit)
    if args.json:
        _print_json({"ok": True, "jobs": jobs})
        return 0
    if not jobs:
        print("Chưa có job chạy nền xuyên đêm nào.")
        return 0
    print(f"{'JOB ID':<12} {'STATUS':<11} {'GPU':<7} {'SESSION':<14} {'LABEL':<22} DRIVE LINK")
    print("-" * 100)
    for j in jobs:
        print(
            f"{j['job_id']:<12} {j['status']:<11} {str(j.get('gpu') or '-'):<7} "
            f"{str(j.get('session_name') or '')[:14]:<14} {str(j.get('label') or '')[:22]:<22} {j.get('folder_url') or '-'}"
        )
    return 0


# -------------------- Argument Parser --------------------


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--url", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    common.add_argument("--key", default=argparse.SUPPRESS, help="Ghi đè API Key")
    common.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Xuất kết quả dạng JSON chuẩn")

    parser = argparse.ArgumentParser(
        prog="colab",
        description="Colab CLI Hub - Điều khiển Google Colab GPU/TPU theo chuẩn google-colab-cli qua API Key.",
    )
    parser.add_argument("--version", action="version", version=f"colab-cli-hub {__version__}")
    parser.add_argument("--url", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--key", default=None, help="Ghi đè API Key (mặc định đọc từ ~/.colab-hub/config.json hoặc COLAB_HUB_KEY)")
    parser.add_argument("--json", action="store_true", default=False, help="Xuất kết quả dạng JSON chuẩn")

    sub = parser.add_subparsers(dest="command", required=True)

    # 1. Authentication (Broker API Key)
    p_login = sub.add_parser("login", help="Đăng nhập bằng API Key (gõ `colab login` rồi nhập Key khi được hỏi)")
    p_login.add_argument("key_arg", nargs="?", default=None, help="API Key tùy chọn (bỏ trống để nhập ẩn sau khi nhấn Enter)")
    p_login.add_argument("--key", default=None, help="API Key (tùy chọn cho script tự động)")
    p_login.add_argument("--url", default=None, help=argparse.SUPPRESS)
    p_login.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Xuất kết quả dạng JSON chuẩn")
    p_login.set_defaults(func=cmd_login)

    p_logout = sub.add_parser("logout", parents=[common], help="Đăng xuất và xóa API Key đã lưu cục bộ")
    p_logout.set_defaults(func=cmd_logout)

    # 2. Session & Provisioning
    p_new = sub.add_parser("new", parents=[common], help="Tạo phiên Colab mới (CPU mặc định, hoặc --gpu / --tpu)")
    p_new.add_argument("-s", "--session", default=None, help="Tên phiên (ví dụ: train1)")
    p_new.add_argument("-g", "--gpu", default=None, help="Loại GPU: T4, L4, G4, A100, H100")
    p_new.add_argument("--tpu", default=None, help="Loại TPU: v5e1, v6e1")
    p_new.add_argument("--high-mem", action="store_true", help="Tùy chọn bật High-RAM (mặc định tắt = Standard RAM để tiết kiệm CU)")
    p_new.add_argument(
        "--wait",
        default=None,
        help="Thời gian treo chờ cấp máy (mặc định 10m cho A100/H100/G4, 125s cho loại khác; hỗ trợ: fast, normal, long, persist hoặc 60s, 5m, 15m, 1h)",
    )
    p_new.set_defaults(func=cmd_new)

    p_sessions = sub.add_parser("sessions", parents=[common], help="Liệt kê các phiên Colab đang hoạt động")
    p_sessions.add_argument("--all", action="store_true", help="Hiển thị cả các phiên đã dừng")
    p_sessions.set_defaults(func=cmd_sessions)

    p_status = sub.add_parser("status", parents=[common], help="Xem trạng thái phiên và thông tin hạn mức API Key")
    p_status.add_argument("-s", "--session", default=None, help="Tên phiên hoặc session_id cụ thể (bỏ trống để xem tổng quan)")
    p_status.set_defaults(func=cmd_status)

    p_usage = sub.add_parser("usage", parents=[common], help="Xem hạn mức và số Compute Units (CU) đã sử dụng")
    p_usage.set_defaults(func=cmd_usage)

    p_ka = sub.add_parser("keepalive", parents=[common], help="Giữ sống phiên Colab đang chạy lâu")
    p_ka.add_argument("-s", "--session", default=None, help="Tên phiên (có thể bỏ trống nếu chỉ có 1 phiên đang chạy)")
    p_ka.set_defaults(func=cmd_keepalive)

    p_stop = sub.add_parser("stop", parents=[common], help="Tắt và giải phóng GPU/TPU của phiên Colab")
    p_stop.add_argument("-s", "--session", default=None, help="Tên phiên (có thể bỏ trống nếu chỉ có 1 phiên đang chạy)")
    p_stop.set_defaults(func=cmd_stop)

    # 3. Execution & Interaction
    p_exec = sub.add_parser(
        "exec",
        parents=[common],
        help="Chạy code Python, file .py, notebook .ipynb, hoặc lệnh bash (--shell) trên phiên Colab",
    )
    p_exec.add_argument("-s", "--session", default=None, help="Tên phiên (bỏ trống nếu chỉ có 1 phiên đang chạy)")
    p_exec.add_argument("-f", "--file", default=None, help="Đường dẫn file .py hoặc .ipynb cục bộ")
    p_exec.add_argument("-o", "--output", default=None, help="Đường dẫn tải về file .ipynb đã chạy kèm kết quả (dùng với -f *.ipynb)")
    p_exec.add_argument("--output-image", default=None, help="Đường dẫn lưu ảnh biểu đồ PNG trích xuất từ notebook")
    p_exec.add_argument("--shell", action="store_true", help="Chạy như lệnh bash shell thay vì Python")
    p_exec.add_argument("--timeout", type=int, default=300, help="Timeout thực thi (giây, tối đa 1800)")
    p_exec.add_argument("code", nargs="*", help="Đoạn mã Python hoặc lệnh bash (khi kèm --shell)")
    p_exec.set_defaults(func=cmd_exec)

    p_run = sub.add_parser(
        "run",
        parents=[common],
        help="Chạy 1 lần: tự tạo VM -> chạy file .py/.ipynb -> tải kết quả -> tự tắt VM (trừ khi kèm --keep)",
    )
    p_run.add_argument("-s", "--session", default=None, help="Tên phiên tạm tùy chọn")
    p_run.add_argument("-g", "--gpu", default=None, help="Loại GPU: T4, L4, G4, A100, H100")
    p_run.add_argument("--tpu", default=None, help="Loại TPU: v5e1, v6e1")
    p_run.add_argument("--high-mem", action="store_true", help="Tùy chọn bật High-RAM (mặc định tắt = Standard RAM)")
    p_run.add_argument("--keep", action="store_true", help="Giữ lại phiên VM sau khi chạy xong thay vì tự tắt")
    p_run.add_argument("-o", "--output", default=None, help="Đường dẫn tải file .ipynb kết quả (khi chạy file .ipynb)")
    p_run.add_argument("--output-image", default=None, help="Đường dẫn lưu ảnh PNG trích xuất từ notebook")
    p_run.add_argument("--timeout", type=int, default=600, help="Timeout thực thi (giây, tối đa 1800)")
    p_run.add_argument(
        "--wait",
        default=None,
        help="Thời gian treo chờ cấp máy (mặc định 10m cho A100/H100/G4, 125s cho loại khác; hỗ trợ: fast, normal, long, persist hoặc 60s, 5m, 15m)",
    )
    p_run.add_argument("file", help="Đường dẫn file .py, .ipynb hoặc .sh cục bộ cần chạy")
    p_run.add_argument("script_args", nargs=argparse.REMAINDER, help="Tham số truyền thêm cho script")
    p_run.set_defaults(func=cmd_run)

    p_repl = sub.add_parser("repl", parents=[common], help="Mở phiên Python REPL tương tác trên Colab (hoặc pipe từ stdin)")
    p_repl.add_argument("-s", "--session", default=None, help="Tên phiên (bỏ trống nếu chỉ có 1 phiên đang chạy)")
    p_repl.add_argument("--timeout", type=int, default=300, help="Timeout mỗi lệnh (giây)")
    p_repl.set_defaults(func=cmd_repl)

    p_inst = sub.add_parser("install", parents=[common], help="Cài đặt thư viện Python lên phiên Colab (ưu tiên uv, dự phòng pip)")
    p_inst.add_argument("-s", "--session", default=None, help="Tên phiên (bỏ trống nếu chỉ có 1 phiên đang chạy)")
    p_inst.add_argument("-r", "--requirements", default=None, help="Đường dẫn file requirements.txt cục bộ")
    p_inst.add_argument("-U", "--upgrade", action="store_true", help="Nâng cấp thư viện lên bản mới nhất")
    p_inst.add_argument("--timeout", type=int, default=600, help="Timeout cài đặt (giây)")
    p_inst.add_argument("packages", nargs="*", help="Danh sách tên thư viện cần cài")
    p_inst.set_defaults(func=cmd_install)

    # 4. File Management
    p_ls = sub.add_parser("ls", parents=[common], help="Liệt kê file và thư mục trên Colab")
    p_ls.add_argument("-s", "--session", default=None, help="Tên phiên (bỏ trống nếu chỉ có 1 phiên đang chạy)")
    p_ls.add_argument("path", nargs="?", default="/content", help="Đường dẫn thư mục trên Colab (mặc định: /content)")
    p_ls.set_defaults(func=cmd_ls)

    p_up = sub.add_parser("upload", parents=[common], help="Tải file nhỏ (<= 50 MB) từ máy lên Colab")
    p_up.add_argument("-s", "--session", default=None, help="Tên phiên (bỏ trống nếu chỉ có 1 phiên đang chạy)")
    p_up.add_argument("local_path", help="File nguồn trên máy cục bộ")
    p_up.add_argument("remote_path", nargs="?", default=None, help="Đường dẫn đích trên Colab (mặc định: /content/<tên_file>)")
    p_up.set_defaults(func=cmd_upload)

    p_dl = sub.add_parser("download", parents=[common], help="Tải file kết quả từ Colab về máy (dùng --direct cho file > 50 MB)")
    p_dl.add_argument("-s", "--session", default=None, help="Tên phiên (bỏ trống nếu chỉ có 1 phiên đang chạy)")
    p_dl.add_argument("remote_path", help="Đường dẫn file trên Colab (ví dụ: /content/metrics.json)")
    p_dl.add_argument("local_path", nargs="?", default=None, help="Đường dẫn lưu cục bộ")
    p_dl.add_argument("--direct", action="store_true", help="Tải trực tiếp từ Colab cho file nặng (> 50 MB, không qua máy chủ trung gian)")
    p_dl.add_argument("--ttl", type=int, default=900, help="Thời hạn link tải trực tiếp (giây, mặc định 900)")
    p_dl.set_defaults(func=cmd_download)

    p_rm = sub.add_parser("rm", parents=[common], help="Xóa file hoặc thư mục (-r) trên Colab")
    p_rm.add_argument("-s", "--session", default=None, help="Tên phiên (bỏ trống nếu chỉ có 1 phiên đang chạy)")
    p_rm.add_argument("-r", "--recursive", action="store_true", help="Xóa đệ quy cả thư mục")
    p_rm.add_argument("paths", nargs="+", help="Đường dẫn file/thư mục trên Colab cần xóa")
    p_rm.set_defaults(func=cmd_rm)

    p_edit = sub.add_parser("edit", parents=[common], help="Mở chỉnh sửa file trên Colab bằng trình soạn thảo cục bộ ($EDITOR)")
    p_edit.add_argument("-s", "--session", default=None, help="Tên phiên (bỏ trống nếu chỉ có 1 phiên đang chạy)")
    p_edit.add_argument("remote_path", help="Đường dẫn file trên Colab")
    p_edit.set_defaults(func=cmd_edit)

    # 5. Google Drive 60 TB Vault & Overnight Jobs
    p_save = sub.add_parser(
        "save",
        parents=[common],
        help="Đẩy thẳng file/thư mục (checkpoint, data, .ipynb) từ Colab lên Google Drive 60 TB và trả về link tải",
    )
    p_save.add_argument("-s", "--session", default=None, help="Tên phiên (bỏ trống nếu chỉ có 1 phiên đang chạy)")
    p_save.add_argument("--label", default=None, help="Tên thư mục gợi nhớ trên Google Drive")
    p_save.add_argument("paths", nargs="+", help="Các đường dẫn file/thư mục trên Colab cần lưu lên Drive")
    p_save.set_defaults(func=cmd_save)

    p_art = sub.add_parser(
        "artifacts",
        parents=[common],
        help="Xem danh sách toàn bộ link Google Drive kết quả đã lưu của API Key",
    )
    p_art.add_argument("--limit", type=int, default=30, help="Số bản ghi tối đa (mặc định 30)")
    p_art.set_defaults(func=cmd_artifacts)

    p_sub = sub.add_parser(
        "submit",
        parents=[common],
        help="Gửi job chạy treo xuyên đêm (tắt máy đi ngủ -> VPS tự giữ phiên, tự lưu kết quả lên Google Drive 60 TB)",
    )
    p_sub.add_argument("-s", "--session", default=None, help="Tên phiên Colab (đang chạy hoặc tên mới khi kèm --gpu/--tpu)")
    p_sub.add_argument("-g", "--gpu", default=None, help="Tự tạo phiên GPU mới trước khi chạy (T4, L4, G4, A100, H100)")
    p_sub.add_argument("--tpu", default=None, help="Tự tạo phiên TPU mới trước khi chạy (v5e1, v6e1)")
    p_sub.add_argument("--high-mem", action="store_true", help="Tùy chọn bật High-RAM khi tạo phiên mới (mặc định Standard RAM)")
    p_sub.add_argument("--wait", default=None, help="Thời gian chờ cấp GPU nếu kèm --gpu/--tpu (mặc định 10m cho A100/H100/G4)")
    p_sub.add_argument("-f", "--file", default=None, help="File cục bộ .py, .sh hoặc .ipynb cần chạy xuyên đêm")
    p_sub.add_argument("--remote-file", default=None, help="File .py hoặc .ipynb đã có sẵn trên Colab")
    p_sub.add_argument("--shell", default=None, help="Lệnh bash cần chạy xuyên đêm (thay cho -f)")
    p_sub.add_argument("--save", nargs="+", default=[], help="Các file/thư mục trên Colab cần tự động đẩy lên Google Drive khi xong")
    p_sub.add_argument("--sync-every", type=int, default=0, help="Tự động đồng bộ checkpoint lên Drive mỗi N phút (0 = chỉ lưu khi xong)")
    p_sub.add_argument("--auto-stop", action="store_true", help="Tự động tắt giải phóng GPU sau khi lưu kết quả lên Drive thành công")
    p_sub.add_argument("--label", default=None, help="Tên gợi nhớ cho job và thư mục Drive")
    p_sub.add_argument("script_args", nargs=argparse.REMAINDER, help="Tham số truyền thêm cho script .py")
    p_sub.set_defaults(func=cmd_submit)

    p_jobs = sub.add_parser(
        "jobs",
        parents=[common],
        help="Xem trạng thái các job chạy xuyên đêm và lấy link tải kết quả Google Drive",
    )
    p_jobs.add_argument("job_id", nargs="?", default=None, help="Mã job cụ thể (bỏ trống để xem toàn bộ danh sách)")
    p_jobs.add_argument("--cancel", action="store_true", help="Dừng job đang chạy")
    p_jobs.add_argument("--limit", type=int, default=30, help="Số job hiển thị tối đa (mặc định 30)")
    p_jobs.set_defaults(func=cmd_jobs)

    # 6. Utility
    p_ver = sub.add_parser("version", parents=[common], help="Xem phiên bản colab-cli-hub")
    p_ver.set_defaults(func=cmd_version)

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
