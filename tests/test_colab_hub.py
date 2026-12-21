"""Unit tests for colab-cli-hub CLI, Client, and MCP Server (official google-colab-cli parity)."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

from colab_hub.cli import build_parser, main as cli_main
from colab_hub.client import (
    ColabHubClient,
    ColabHubError,
    DEFAULT_BROKER_URL,
    LEGACY_BROKER_URL,
    _MARKER_BEGIN,
    _MARKER_END,
    default_wait_seconds,
    parse_wait_seconds,
)
from colab_hub.mcp_server import TOOLS, handle_rpc


class TestColabHubStandardized(unittest.TestCase):
    def test_cli_parser_official_commands(self) -> None:
        parser = build_parser()

        # new: CPU default, --gpu, --tpu, --high-mem, --wait
        a_cpu = parser.parse_args(["new"])
        self.assertIsNone(a_cpu.gpu)
        self.assertIsNone(a_cpu.tpu)
        self.assertIsNone(a_cpu.wait)

        a_gpu = parser.parse_args(["new", "-s", "job1", "--gpu", "A100", "--high-mem", "--wait", "15m"])
        self.assertEqual(a_gpu.session, "job1")
        self.assertEqual(a_gpu.gpu, "A100")
        self.assertTrue(a_gpu.high_mem)
        self.assertEqual(a_gpu.wait, "15m")

        a_tpu = parser.parse_args(["new", "--tpu", "v5e1"])
        self.assertEqual(a_tpu.tpu, "v5e1")

        # sessions, status [-s], usage, version
        self.assertEqual(parser.parse_args(["sessions", "--all"]).command, "sessions")
        self.assertEqual(parser.parse_args(["status", "-s", "job1"]).session, "job1")
        self.assertEqual(parser.parse_args(["usage", "--json"]).command, "usage")
        self.assertEqual(parser.parse_args(["version"]).command, "version")

        # exec with notebook + output + output-image + optional -s
        a_ex = parser.parse_args(
            ["exec", "-f", "nb.ipynb", "--output", "out.ipynb", "--output-image", "plot.png"]
        )
        self.assertIsNone(a_ex.session)
        self.assertEqual(a_ex.file, "nb.ipynb")
        self.assertEqual(a_ex.output, "out.ipynb")
        self.assertEqual(a_ex.output_image, "plot.png")

        # run fire-and-forget forwarding trailing script flags cleanly
        a_run = parser.parse_args(["run", "--gpu", "G4", "--wait", "long", "train.py", "--epochs", "10"])
        self.assertEqual(a_run.command, "run")
        self.assertEqual(a_run.gpu, "G4")
        self.assertEqual(a_run.wait, "long")
        self.assertEqual(a_run.file, "train.py")
        self.assertEqual(a_run.script_args, ["--epochs", "10"])

        # file commands: ls, upload, download --direct, rm -r, edit, install, repl
        self.assertEqual(parser.parse_args(["ls", "/content/data"]).path, "/content/data")
        a_up = parser.parse_args(["upload", "./a.py"])
        self.assertEqual(a_up.local_path, "./a.py")
        self.assertIsNone(a_up.remote_path)

        a_dl = parser.parse_args(["download", "/content/best.pt", "./best.pt", "--direct"])
        self.assertTrue(a_dl.direct)

        a_rm = parser.parse_args(["rm", "-r", "/content/tmp"])
        self.assertTrue(a_rm.recursive)
        self.assertEqual(a_rm.paths, ["/content/tmp"])

        a_inst = parser.parse_args(["install", "-r", "requirements.txt", "torch"])
        self.assertEqual(a_inst.requirements, "requirements.txt")
        self.assertEqual(a_inst.packages, ["torch"])

        self.assertEqual(parser.parse_args(["edit", "/content/cfg.yaml"]).remote_path, "/content/cfg.yaml")
        self.assertEqual(parser.parse_args(["repl"]).command, "repl")

        # --json before and after subcommand
        self.assertTrue(parser.parse_args(["--json", "status"]).json)
        self.assertTrue(parser.parse_args(["status", "--json"]).json)
        self.assertTrue(parser.parse_args(["new", "--gpu", "L4", "--json"]).json)

        # save, artifacts, submit, jobs
        a_save = parser.parse_args(["save", "-s", "job1", "/content/a.pt", "/content/out", "--label", "run1"])
        self.assertEqual(a_save.command, "save")
        self.assertEqual(a_save.paths, ["/content/a.pt", "/content/out"])
        self.assertEqual(a_save.label, "run1")

        self.assertEqual(parser.parse_args(["artifacts", "--limit", "10"]).limit, 10)

        a_sub = parser.parse_args(
            ["submit", "--gpu", "L4", "-f", "train.py", "--save", "/content/ckpt", "--sync-every", "30", "--auto-stop"]
        )
        self.assertEqual(a_sub.command, "submit")
        self.assertEqual(a_sub.gpu, "L4")
        self.assertEqual(a_sub.save, ["/content/ckpt"])
        self.assertEqual(a_sub.sync_every, 30)
        self.assertTrue(a_sub.auto_stop)

        a_jobs = parser.parse_args(["jobs", "bg_1234", "--cancel"])
        self.assertEqual(a_jobs.job_id, "bg_1234")
        self.assertTrue(a_jobs.cancel)

        # login zero-arg interactive
        a_login = parser.parse_args(["login"])
        self.assertIsNone(a_login.key_arg)
        self.assertIsNone(a_login.key)

    def test_wait_defaults_and_custom_modes(self) -> None:
        # Heavy/scarce GPUs default to 10 minutes (600s)
        for heavy in ("A100", "a100", "H100", "G4"):
            self.assertEqual(default_wait_seconds(heavy), 600)
            self.assertEqual(parse_wait_seconds(None, heavy), 600)
            self.assertEqual(parse_wait_seconds("auto", heavy), 600)

        # Standard accelerators default to 125s
        for std in ("CPU", "T4", "L4", "V5E1", "V6E1"):
            self.assertEqual(default_wait_seconds(std), 125)
            self.assertEqual(parse_wait_seconds(None, std), 125)

        # Presets and explicit durations
        self.assertEqual(parse_wait_seconds("fast", "A100"), 60)
        self.assertEqual(parse_wait_seconds("normal", "A100"), 125)
        self.assertEqual(parse_wait_seconds("long", "T4"), 600)
        self.assertEqual(parse_wait_seconds("persist", "H100"), 1800)
        self.assertEqual(parse_wait_seconds("90s", "A100"), 90)
        self.assertEqual(parse_wait_seconds("3m", "A100"), 180)
        self.assertEqual(parse_wait_seconds("15m", "H100"), 900)
        self.assertEqual(parse_wait_seconds("1h", "G4"), 3600)
        self.assertEqual(parse_wait_seconds(300, "T4"), 300)

        with self.assertRaises(ColabHubError):
            parse_wait_seconds("invalid-time", "A100")

    def test_create_session_polls_continuous_job_and_cancels_on_ctrl_c(self) -> None:
        client = ColabHubClient(base_url="https://example.invalid", api_key="ck_test")
        calls: list[tuple[str, str]] = []

        def _job_req(method: str, path: str, *_args, **_kwargs):
            calls.append((method, path))
            if method == "POST" and path == "/v1/sessions/jobs":
                return {
                    "ok": True,
                    "job": {
                        "job_id": "j_1234",
                        "status": "running",
                        "elapsed_sec": 0.1,
                        "wait_seconds": 600,
                        "racing_total": 3,
                        "attempts_total": 0,
                        "status_counts": {"waiting": 3},
                    },
                }
            if method == "GET" and path == "/v1/sessions/jobs/j_1234":
                return {
                    "ok": True,
                    "job": {
                        "job_id": "j_1234",
                        "status": "succeeded",
                        "elapsed_sec": 4.2,
                        "wait_seconds": 600,
                        "session": {"session_id": "s_ok", "session_name": "a100-job", "gpu": "A100"},
                    },
                }
            raise AssertionError(f"Unexpected call: {method} {path}")

        with (
            patch.object(client, "_request_json", side_effect=_job_req),
            patch("colab_hub.client.time.sleep", return_value=None),
        ):
            sess = client.create_session(session_name="a100-job", gpu="A100", wait_seconds=600)
        self.assertEqual(sess["session_id"], "s_ok")
        self.assertEqual(calls, [("POST", "/v1/sessions/jobs"), ("GET", "/v1/sessions/jobs/j_1234")])

        # 403 must NOT poll or retry
        with patch.object(
            client, "_request_json", side_effect=ColabHubError("HTTP 403: forbidden", status_code=403)
        ) as m_req:
            with self.assertRaises(ColabHubError) as ctx:
                client.create_session(gpu="A100", wait_seconds=600)
            self.assertEqual(ctx.exception.status_code, 403)
            self.assertEqual(m_req.call_count, 1)

        # KeyboardInterrupt during polling must send DELETE /v1/sessions/jobs/<id>
        cancel_calls: list[tuple[str, str]] = []

        def _cancel_req(method: str, path: str, *_args, **_kwargs):
            cancel_calls.append((method, path))
            if method == "POST":
                return {"ok": True, "job": {"job_id": "j_9999", "status": "running"}}
            return {"ok": True, "job": {"job_id": "j_9999", "status": "cancelled"}}

        with (
            patch.object(client, "_request_json", side_effect=_cancel_req),
            patch("colab_hub.client.time.sleep", side_effect=KeyboardInterrupt),
        ):
            with self.assertRaises(KeyboardInterrupt):
                client.create_session(gpu="A100", wait_seconds=600)
        self.assertIn(("DELETE", "/v1/sessions/jobs/j_9999"), cancel_calls)

    def test_removed_legacy_aliases_rejected(self) -> None:
        parser = build_parser()
        for legacy in ("push", "pull", "list", "whoami", "unassign"):
            with self.assertRaises(SystemExit), patch("sys.stderr", new=io.StringIO()):
                parser.parse_args([legacy])

    def test_auto_resolve_single_session(self) -> None:
        client = ColabHubClient(base_url="https://example.invalid", api_key="ck_test")
        with patch.object(client, "sessions", return_value=[{"session_name": "only-one"}]):
            self.assertEqual(client.resolve_session(None), "only-one")
        with patch.object(client, "sessions", return_value=[]):
            with self.assertRaises(ColabHubError):
                client.resolve_session(None)
        with patch.object(
            client, "sessions", return_value=[{"session_name": "a"}, {"session_name": "b"}]
        ):
            with self.assertRaises(ColabHubError):
                client.resolve_session(None)

    def test_run_ephemeral_always_stops_without_keep(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "hello.py"
            script.write_text("print('hi')\n", encoding="utf-8")

            mock_client = MagicMock()
            mock_client.create_session.return_value = {
                "session_id": "s_1234",
                "session_name": "run-abc",
                "gpu": "T4",
            }
            mock_client.exec.return_value = {"ok": True, "exit_code": 0, "stdout": "hi\n", "stderr": ""}
            mock_client.stop_session.return_value = {"ok": True, "session_name": "run-abc", "session_id": "s_1234"}

            buf_out = io.StringIO()
            with (
                patch("colab_hub.cli.ColabHubClient", return_value=mock_client),
                patch("sys.stdout", new=buf_out),
            ):
                rc = cli_main(["run", "--gpu", "T4", "--json", str(script), "--arg", "1"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf_out.getvalue())
            self.assertTrue(payload["ok"])
            self.assertTrue(payload["stopped"])
            mock_client.upload_file.assert_called_once()
            exec_call_cmd = mock_client.exec.call_args[0][1]
            self.assertIn("--arg", exec_call_cmd)
            self.assertIn("1", exec_call_cmd)
            mock_client.stop_session.assert_called_once_with("s_1234")

    def test_exec_notebook_flow(self) -> None:
        client = ColabHubClient(base_url="https://example.invalid", api_key="ck_test")
        with tempfile.TemporaryDirectory() as td:
            nb = Path(td) / "demo.ipynb"
            nb.write_text(json.dumps({"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}), encoding="utf-8")
            out_nb = Path(td) / "demo_out.ipynb"

            fake_meta = {
                "ok": True,
                "remote_output": "/content/demo_out.ipynb",
                "cell_count": 2,
                "executed_cells": 2,
                "remote_images": [],
            }
            fake_exec_res = {
                "ok": True,
                "exit_code": 0,
                "stdout": f"hello cell\n{_MARKER_BEGIN}{json.dumps(fake_meta)}{_MARKER_END}\n",
                "stderr": "",
            }
            with (
                patch.object(client, "upload_file", return_value={"ok": True}) as m_up,
                patch.object(client, "exec", return_value=fake_exec_res),
                patch.object(
                    client,
                    "download_file",
                    return_value={"ok": True, "local_path": str(out_nb), "size_bytes": 123},
                ) as m_dl,
            ):
                res = client.exec_notebook("s1", nb, output_ipynb=out_nb)
            self.assertTrue(res["ok"])
            self.assertEqual(res["local_output"], str(out_nb))
            self.assertEqual(res["stdout"], "hello cell")
            m_up.assert_called_once()
            m_dl.assert_called_once_with("s1", "/content/demo_out.ipynb", out_nb)

    def test_mcp_initialize_and_official_tools(self) -> None:
        init_resp = handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert init_resp is not None
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "colab-cli-hub")

        list_resp = handle_rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        assert list_resp is not None
        names = [t["name"] for t in list_resp["result"]["tools"]]
        self.assertEqual(len(names), len(TOOLS))
        for expected in (
            "colab_status",
            "colab_usage",
            "colab_sessions",
            "colab_new",
            "colab_exec",
            "colab_install",
            "colab_ls",
            "colab_upload",
            "colab_download",
            "colab_rm",
            "colab_keepalive",
            "colab_stop",
            "colab_save",
            "colab_artifacts",
            "colab_submit",
            "colab_jobs",
        ):
            self.assertIn(expected, names)

    def test_client_missing_config_raises(self) -> None:
        with patch("colab_hub.client.load_saved_config", return_value={}), patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(ColabHubError):
                ColabHubClient()

    def test_default_url_and_automatic_failover(self) -> None:
        self.assertEqual(DEFAULT_BROKER_URL, "https://nguyentrongkhoi.cv")

        # Default client includes backup fallback URL
        with patch("colab_hub.client.load_saved_config", return_value={"key": "ck_test"}), patch.dict(
            "os.environ", {}, clear=True
        ):
            client = ColabHubClient()
        self.assertEqual(client.base_url, DEFAULT_BROKER_URL)
        self.assertEqual(client._candidate_urls, [DEFAULT_BROKER_URL, LEGACY_BROKER_URL])

        # Legacy saved URL fails over automatically to primary domain on TLS/network timeout
        client_legacy = ColabHubClient(base_url=LEGACY_BROKER_URL, api_key="ck_test")
        seen_urls: list[str] = []

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self) -> bytes:
                return b'{"ok": true, "key": {"name": "demo"}}'

        def _fake_urlopen(req, **_kwargs):
            seen_urls.append(req.full_url)
            if req.full_url.startswith(LEGACY_BROKER_URL):
                raise urllib.error.URLError("TLS handshake timed out")
            return _FakeResp()

        with patch("colab_hub.client.urllib.request.urlopen", side_effect=_fake_urlopen):
            info = client_legacy.me()
        self.assertTrue(info["ok"])
        self.assertEqual(client_legacy.base_url, DEFAULT_BROKER_URL)
        self.assertEqual(
            seen_urls,
            [f"{LEGACY_BROKER_URL}/v1/me", f"{DEFAULT_BROKER_URL}/v1/me"],
        )

        # FastAPI JSON 503 (GPU capacity) must NOT spuriously fail over
        client_api503 = ColabHubClient(base_url=DEFAULT_BROKER_URL, api_key="ck_test")
        err_503 = urllib.error.HTTPError(
            f"{DEFAULT_BROKER_URL}/v1/sessions",
            503,
            "Service Unavailable",
            hdrs={},
            fp=io.BytesIO(b'{"detail": "No H100 slot"}'),
        )
        with patch("colab_hub.client.urllib.request.urlopen", side_effect=err_503) as m_open:
            with self.assertRaises(ColabHubError) as ctx:
                client_api503._request_json("POST", "/v1/sessions", {})
            self.assertEqual(ctx.exception.status_code, 503)
            self.assertEqual(m_open.call_count, 1)

        # Custom private URL must NOT fail over to public hub URLs
        client_custom = ColabHubClient(base_url="https://example.invalid", api_key="ck_test")
        self.assertEqual(client_custom._candidate_urls, ["https://example.invalid"])

    def test_mcp_tool_call_dispatch(self) -> None:
        fake_me = {"ok": True, "key": {"name": "demo", "cu_used": 1.25}, "sessions": []}
        with patch("colab_hub.mcp_server.ColabHubClient") as mock_cls:
            mock_cls.return_value.me.return_value = fake_me
            resp = handle_rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "colab_usage", "arguments": {}},
                }
            )
            assert resp is not None
            self.assertFalse(resp["result"]["isError"])
            payload = json.loads(resp["result"]["content"][0]["text"])
            self.assertEqual(payload["key_name"], "demo")
            self.assertEqual(payload["cu_used"], 1.25)

    def test_no_long_dashes_anywhere_in_repo(self) -> None:
        root = Path(__file__).resolve().parent.parent
        bad: list[str] = []
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if any(p in {".git", "__pycache__", ".pytest_cache", "dist", "build"} for p in path.parts):
                continue
            if path.suffix.lower() not in {".py", ".md", ".toml", ".txt", ".json"}:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for ch_name, ch in (("en-dash", "\u2013"), ("em-dash", "\u2014")):
                if ch in text:
                    bad.append(f"{path.relative_to(root)} contains {ch_name}")
        self.assertEqual(bad, [], f"Long dashes found: {bad}")


if __name__ == "__main__":
    unittest.main()
