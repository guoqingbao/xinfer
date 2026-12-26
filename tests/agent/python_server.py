"""Exercise the installed wheel's server entry point without loading a model."""
import inspect
import io
import sys
import unittest
from unittest.mock import patch

from xinfer import server


class ServerTests(unittest.TestCase):
    def launch(self, *options):
        signature = inspect.signature(server.Engine.start_server)
        with patch.object(sys, "argv", ["xinfer.server", "--m", "Qwen/Qwen3-8B", *options]):
            args = server.parse_args()
        with patch.object(server, "Engine") as engine:
            server.run_server(args)
        call = engine.return_value.start_server.call_args
        # Verify that the packaged extension accepts the arguments sent by server.py.
        return signature.bind(None, *call.args, **call.kwargs).arguments

    def test_agent(self):
        args = self.launch(
            "--agent", "--port", "9000", "--host", "127.0.0.1",
            "--agent-root", "/project", "--agent-data", "/data",
            "--agent-bind", "127.0.0.1",
        )
        self.assertTrue(args["agent"])
        self.assertEqual(args["port"], 9000)
        self.assertEqual(args["host"], "127.0.0.1")
        self.assertEqual(args["agent_bind"], "127.0.0.1")
        self.assertEqual(args["agent_root"], "/project")
        self.assertEqual(args["agent_data"], "/data")

    def test_existing_modes(self):
        for flags in ([], ["--ui-server"]):
            args = self.launch(*flags)
            self.assertFalse(args["agent"])
            self.assertEqual(args["with_ui_server"], bool(flags))
            self.assertEqual(args["port"], 8000)

    def test_invalid_options(self):
        for flags in (["--agent", "--pd-server"], ["--agent-root", "/project"],
                      ["--agent", "--port", "65534"], ["--agent", "--agent-bind", "bad"]):
            with self.subTest(flags=flags), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                self.launch(*flags)


if __name__ == "__main__":
    unittest.main()
