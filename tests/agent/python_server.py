"""Exercise the installed wheel's server entry point without loading a model."""
import inspect
import io
import os
import socket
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

    def test_server_defaults(self):
        for flags in ([], ["--ui-server"], ["--agent"]):
            args = self.launch(*flags)
            self.assertEqual(args["agent"], "--agent" in flags)
            self.assertEqual(args["with_ui_server"], "--ui-server" in flags)
            # All modes delegate the host default to the native resolver.
            self.assertIsNone(args["host"])
            self.assertEqual(args["port"], 8000)

    @unittest.skipUnless(os.name == "posix", "Unix supervisor")
    def test_agent_switch_and_rollback(self):
        from xinfer.xinfer import _AgentSupervisor
        original = ["--agent", "--w", "/original", "--port", "9000", "--isq", "q4"]
        supervisor = _AgentSupervisor(original)

        def worker(message):
            parent, child = socket.socketpair()
            with parent, child:
                supervisor.login(parent.fileno())
                with child.makefile("rb") as stream:
                    login = stream.read(65)
                child.sendall(message)
                child.close()
                return login, supervisor.next_args(parent.fileno())

        login, argv = worker(b'ready\n{"switch":{"path":"/next.gguf","devices":[0]}}\n')
        args = server.parse_args(argv)
        self.assertEqual((args.m, args.d, args.port), ("/next.gguf", "0", 9000))
        self.assertIsNone(args.w)
        self.assertIsNone(args.isq)
        # Replacement exits before readiness. Roll back once and preserve login.
        self.assertEqual(worker(b""), (login, original))
        restored, argv = worker(b'ready\n"restart"\n')
        # The restore bit shares the flags byte with supervisor capabilities.
        self.assertEqual(restored, bytes([login[0] | 1]) + login[1:])
        self.assertEqual(argv, original)
        self.assertEqual(worker(b'ready\n"stop"\n'), (login, None))

    def test_invalid_options(self):
        for flags in (["--agent", "--pd-server"], ["--agent-root", "/project"],
                      ["--agent", "--port", "65534"], ["--agent", "--agent-bind", "bad"]):
            with self.subTest(flags=flags), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                self.launch(*flags)


if __name__ == "__main__":
    unittest.main()
