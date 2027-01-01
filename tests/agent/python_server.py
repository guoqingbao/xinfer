"""Exercise the installed wheel's server entry point without loading a model."""
import inspect
import io
import json
import os
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from xinfer import server


class ServerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.model = Path(directory.name)
        (self.model / "model.safetensors").touch()

    def launch(self, *options):
        signature = inspect.signature(server.Engine.start_server)
        with patch.object(sys, "argv", ["xinfer.server", "--m", str(self.model), *options]):
            args = server.parse_args()
        with patch.object(server, "Engine") as engine:
            server.run_server(args)
        call = engine.return_value.start_server.call_args
        # Verify that the packaged extension accepts the arguments sent by server.py.
        return signature.bind(None, *call.args, **call.kwargs).arguments

    @unittest.skipUnless(os.name == "posix", "Requires a pseudo-terminal")
    def test_spawned_server_gguf_menu(self):
        import fcntl
        import pty
        import select
        import struct
        import subprocess
        import termios
        import time

        (self.model / "model.safetensors").unlink()
        for name in ("DeepSeek-V4.1-Flash-1214-IQ1_S", "DeepSeek-V4.1-Flash-1214-IQ2_XXS",
                     "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL", "dspark-DeepSeek-V4.1-Flash-1214-MXFP4"):
            (self.model / (name + ".gguf")).touch()

        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 32, 130, 0, 0))
        with os.fdopen(slave, "rb") as tty:
            proc = subprocess.Popen(
                [sys.executable, "-m", "xinfer.server", "--m", str(self.model)],
                stdin=tty, stdout=tty, stderr=tty,
                env=dict(os.environ, HF_HUB_OFFLINE="1", TERM="xterm-256color"),
            )

        def read_until(label):
            output = b""
            deadline = time.monotonic() + 15
            while label not in output:
                timeout = max(0, deadline - time.monotonic())
                self.assertTrue(select.select([master], [], [], timeout)[0], output)
                chunk = os.read(master, 16384)
                self.assertTrue(chunk, output)
                output += chunk
            return output

        try:
            menu = read_until(b"Type to filter")
            self.assertIn(b"Model quantization", menu)
            self.assertIn(b"IQ2_XXS", menu)
            os.write(master, b"\x1b[B\r")  # Down, Enter
            selected = read_until(b"Draft model")
            self.assertIn(b"Selected GGUF DeepSeek-V4.1-Flash-1214-IQ2_XXS", selected)
            os.write(master, b"\x1b")  # Cancel before model loading.
            self.assertNotEqual(proc.wait(timeout=10), 0)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)

    def test_gguf_downloads_only_selected_files(self):
        import hashlib
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        # Exercise the installed selector against a Hub that serves no JSON sidecars.
        requests = []
        revision = "a" * 40

        class Hub(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                requests.append(self.path)
                if self.path.startswith(f"/api/models/{repo}/revision/main"):
                    body = json.dumps({"sha": revision, "siblings": [
                        {"rfilename": name, "size": 4} for name in files
                    ]}).encode()
                    self.send_response(200)
                elif self.path in {f"/{repo}/resolve/{revision}/{name}" for name in files}:
                    body = b"GGUF"
                    self.send_response(206)
                    self.send_header("x-repo-commit", revision)
                    self.send_header("etag", hashlib.sha256(self.path.encode()).hexdigest())
                    if self.headers.get("Range") == "bytes=0-0":
                        body = body[:1]
                    self.send_header("Content-Range", f"bytes 0-{len(body)-1}/4")
                else:
                    self.send_error(404)
                    return
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        hub = HTTPServer(("127.0.0.1", 0), Hub)
        self.addCleanup(hub.server_close)
        threading.Thread(target=hub.serve_forever, daemon=True).start()
        self.addCleanup(hub.shutdown)
        env = dict(HF_ENDPOINT=f"http://127.0.0.1:{hub.server_port}", HF_HUB_OFFLINE="0",
                   HF_HOME=str(self.model), HF_HUB_CACHE=str(self.model / "hub"))
        cases = [
            ("org/DeepSeek-V4.1-Flash-1214-GGUF", ["DeepSeek-V4.1-Flash-1214-IQ1_M.gguf",
                                                 "Engram-IQ4_NL.gguf", "chat_template.jinja"]),
            ("org/Qwen4-GGUF", ["Q4_K_M/Qwen4-Q4_K_M.gguf"]),
            ("org/Single", ["Llama-Q8_0.gguf"]),
        ]
        for repo, files in cases:
            with self.subTest(repo=repo), patch.dict(os.environ, env), patch.object(server, "Engine"):
                requests.clear()
                args = server.parse_args(["--m", repo, "--mmproj", "none"])
                server.run_server(args)
                self.assertEqual(set(requests), {f"/api/models/{repo}/revision/main?blobs=true",
                                                 *(f"/{repo}/resolve/{revision}/{f}" for f in files)})
                requests.clear()
                server.run_server(args)
                self.assertEqual(requests, [])

    def test_gguf_server_options_and_restart(self):
        (self.model / "model.safetensors").unlink()
        (self.model / "chat_template.jinja").touch()
        for quant in ("IQ1_S", "IQ2_XXS"):
            folder = self.model / quant
            folder.mkdir()
            for shard in (1, 2):
                (folder / f"DeepSeek-V4.1-Flash-1214-{quant}-{shard:05}-of-00002.gguf").touch()
        engram = self.model / "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf"
        draft = self.model / "dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf"
        vision = self.model / "mmproj-Q8_0.gguf"
        for file in (engram, draft, vision, self.model / "mmproj-BF16.gguf"):
            file.touch()

        original = ["--m", str(self.model), "--agent", "--port", "9000", "--ngram-cache-mib", "256"]
        options = ["--f", "IQ2_XXS", "--ngram", engram.name,
                   "--draft-model", draft.name, "--mmproj", vision.name]

        def check(argv):
            with patch.dict(os.environ, HF_HUB_OFFLINE="1"), patch.object(server, "Engine") as engine:
                server.run_server(server.parse_args(argv))
                self.assertEqual(os.environ["XINFER_V4_NGRAM_CACHE_MIB"], "256")
                self.assertEqual(engine.return_value.start_server.call_args.args[0], 9000)
            cfg = engine.call_args.args[0]
            self.assertIsNone(cfg.model_id)
            self.assertEqual(Path(cfg.weight_file), first)
            self.assertEqual(Path(cfg.weight_path), engram)
            self.assertEqual(Path(cfg.draft_model), draft)

        first = self.model / "IQ2_XXS/DeepSeek-V4.1-Flash-1214-IQ2_XXS-00001-of-00002.gguf"
        check(original + options)
        with self.assertRaisesRegex(SystemExit, "mmproj"):
            check(original + options[:-1] + ["missing.gguf"])

        if os.name == "posix":
            from xinfer.xinfer import _AgentSupervisor
            supervisor = _AgentSupervisor(original)
            selection = dict(file=str(first.relative_to(self.model)), engram=str(engram),
                             draft=str(draft), vision=str(vision))
            parent, child = socket.socketpair()
            with parent, child:
                supervisor.login(parent.fileno())
                with child.makefile("rb") as stream:
                    stream.read(65)
                child.sendall(b"ready " + json.dumps(selection).encode() + b'\n"restart"\n')
                child.close()
                replay = supervisor.next_args(parent.fileno())
            self.assertEqual(server.parse_args(replay).mmproj, str(vision))
            check(replay)

    def test_lora_arguments_reach_native_config(self):
        args = server.parse_args([
            "--w", str(self.model), "--lora", "code=org/code", "--lora", "review=/local/a=b",
            "--lora-max-tenants", "3", "--lora-max-bytes", "1000000",
            "--lora-admin-dir", "/approved", "--lora-allow-base-fallback",
        ])
        with patch.object(server, "Engine") as engine:
            server.run_server(args)
        config = engine.call_args.args[0]
        self.assertEqual(config.lora, {"code": "org/code", "review": "/local/a=b"})
        self.assertEqual(config.lora_max_tenants, 3)
        self.assertEqual(config.lora_max_bytes, 1000000)
        self.assertEqual(config.lora_admin_dir, Path("/approved"))
        self.assertTrue(config.lora_allow_base_fallback)

    def test_lora_defaults_and_per_request_selection(self):
        from xinfer import EngineConfig, SamplingParams
        config = EngineConfig("org/model", max_num_seqs=4)
        self.assertEqual(config.lora, {})
        self.assertEqual(config.lora_max_tenants, 16)
        self.assertEqual(config.lora_max_bytes, 256 << 20)
        self.assertFalse(config.lora_allow_base_fallback)
        self.assertIsNone(config.lora_admin_dir)
        self.assertEqual(config.device_ids, [0])
        self.assertEqual(config.max_num_batched_tokens, 32768)
        config.add_lora("code", "org/code")
        with self.assertRaises(ValueError):
            config.add_lora("code", "/duplicate")
        with self.assertRaises(ValueError):
            EngineConfig(lora={"bad+name": "/adapter"})
        base = SamplingParams(0.0, 32)
        stack = SamplingParams(lora_adapters=["code", "review"])
        self.assertEqual(stack.lora_adapters, ["code", "review"])
        self.assertEqual(base.lora_adapters, [])
        self.assertEqual(EngineConfig().lora, {})

    def test_invalid_lora_flags(self):
        for flags in (["--lora", "incomplete"], ["--lora", "a="], ["--lora", "a:b=dir"],
                      ["--lora", "a=one", "--lora", "a=two"], ["--lora-max-bytes", "-1"]):
            with self.subTest(flags=flags), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                server.parse_args(flags)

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
        for flags in ([], ["--ui-server"], ["--agent"], ["--lora", "terse=/models/terse"]):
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

        original_env = supervisor.offload_env()
        budget = "2048" if original_env[0][0] == "XINFER_METAL_DISK_CACHE_MB" else "0.25"
        action = {"switch": {"path": "/next.gguf", "devices": [0], "offload": {"cache": budget}}}
        login, argv = worker(b"ready\n" + json.dumps(action).encode() + b"\n")
        self.assertEqual(supervisor.offload_env()[0], (original_env[0][0], budget))
        args = server.parse_args(argv)
        self.assertEqual((args.m, args.d, args.port), ("/next.gguf", "0", 9000))
        self.assertIsNone(args.w)
        self.assertIsNone(args.isq)
        # Replacement exits before readiness. Roll back once and preserve login.
        self.assertEqual(worker(b""), (login, original))
        self.assertEqual(supervisor.offload_env(), original_env)
        restored, argv = worker(b'ready\n"restart"\n')
        # The restore bit shares the flags byte with supervisor capabilities.
        self.assertEqual(restored, bytes([login[0] | 1]) + login[1:])
        self.assertEqual(argv, original)
        self.assertEqual(worker(b'ready\n"stop"\n'), (login, None))

    def test_server_help(self):
        with patch("sys.stdout", new_callable=io.StringIO) as output, self.assertRaises(SystemExit) as exit_info:
            server.parse_args(["--help"])
        self.assertEqual(exit_info.exception.code, 0)
        self.assertIn("20% of available RAM", " ".join(output.getvalue().split()))

    def test_engram_host_budget(self):
        for mib in (-1, 0, 8192):
            self.assertEqual(server.parse_args(["--m", str(self.model), "--ngram-cache-mib", str(mib)]).ngram_cache_mib, mib)

    def test_invalid_options(self):
        for flags in (["--ngram-cache-mib", "-2"], ["--agent", "--pd-server"], ["--agent-root", "/project"],
                      ["--agent", "--port", "65534"], ["--agent", "--agent-bind", "bad"]):
            with self.subTest(flags=flags), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                self.launch(*flags)


if __name__ == "__main__":
    unittest.main()
