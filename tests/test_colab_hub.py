"""Unit tests for colab-cli-hub CLI, Client, and MCP Server."""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from colab_hub.cli import build_parser
from colab_hub.client import ColabHubClient, ColabHubError
from colab_hub.mcp_server import TOOLS, handle_rpc


class TestColabHubPublic(unittest.TestCase):
    def test_cli_parser_commands(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["new", "-s", "job1", "-g", "L4", "--high-mem"])
        self.assertEqual(args.command, "new")
        self.assertEqual(args.session, "job1")
        self.assertEqual(args.gpu, "L4")
        self.assertTrue(args.high_mem)

        args_pull = parser.parse_args(["pull", "-s", "job1", "/content/best.pt", "./best.pt", "--direct"])
        self.assertEqual(args_pull.command, "pull")
        self.assertTrue(args_pull.direct)

        # Verify --json works both before and after subcommand
        a1 = parser.parse_args(["--json", "status"])
        a2 = parser.parse_args(["status", "--json"])
        a3 = parser.parse_args(["new", "-s", "j1", "-g", "L4", "--json"])
        self.assertTrue(a1.json and a2.json and a3.json)

        # Verify `colab login` works with zero arguments (interactive prompt)
        a_login = parser.parse_args(["login"])
        self.assertEqual(a_login.command, "login")
        self.assertIsNone(a_login.key_arg)
        self.assertIsNone(a_login.key)

    def test_mcp_initialize_and_tools_list(self) -> None:
        init_resp = handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertIsNotNone(init_resp)
        assert init_resp is not None
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "colab-cli-hub")

        list_resp = handle_rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        assert list_resp is not None
        names = [t["name"] for t in list_resp["result"]["tools"]]
        self.assertEqual(len(names), len(TOOLS))
        for expected in ("colab_status", "colab_new", "colab_exec", "colab_push", "colab_pull", "colab_stop"):
            self.assertIn(expected, names)

    def test_client_missing_config_raises(self) -> None:
        with patch("colab_hub.client.load_saved_config", return_value={}), patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(ColabHubError):
                ColabHubClient()

    def test_mcp_tool_call_dispatch(self) -> None:
        fake_me = {"ok": True, "key": {"name": "demo", "cu_used": 1.25}, "sessions": []}
        with patch("colab_hub.mcp_server.ColabHubClient") as mock_cls:
            mock_cls.return_value.me.return_value = fake_me
            resp = handle_rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "colab_status", "arguments": {}},
                }
            )
            assert resp is not None
            self.assertFalse(resp["result"]["isError"])
            payload = json.loads(resp["result"]["content"][0]["text"])
            self.assertEqual(payload["key"]["name"], "demo")


if __name__ == "__main__":
    unittest.main()
