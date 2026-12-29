"""Check the wheel's runner environment without a GPU or installed extension."""
import importlib
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch


@unittest.skipUnless(sys.platform == "linux", "Linux dynamic loader")
class WheelLoaderTest(unittest.TestCase):
    def test_private_aliases_and_search_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "mock_xinfer"
            package.mkdir()
            shutil.copy(Path(__file__).parents[1] / "python/__init__.py", package)
            (package / "xinfer.py").touch()
            with patch.object(sys, "path", [tmp, *sys.path]):
                module = importlib.import_module("mock_xinfer")
            self.addCleanup(sys.modules.pop, "mock_xinfer")
            self.addCleanup(sys.modules.pop, "mock_xinfer.xinfer")
            for directory in (root / "xinfer.libs", package / "xinfer.libs"):
                directory.mkdir()
                real = directory / "libcublasLt-a4ddaed1.so.12"
                real.touch()
                with patch.dict(os.environ, LD_LIBRARY_PATH="/custom/lib"):
                    env = module._runner_env()
                    self.assertEqual(module._runner_env(), env)
                    self.assertEqual(os.environ["LD_LIBRARY_PATH"], "/custom/lib")
                search = env["LD_LIBRARY_PATH"].split(":")
                self.assertEqual(search[-2:], [str(directory), "/custom/lib"])
                alias = Path(search[-3]) / "libcublasLt.so.12"
                self.assertEqual(alias.resolve(), real)
                self.assertEqual((alias.parent / "libcublasLt.so").resolve(), real)
                self.assertEqual(alias.parent.stat().st_mode & 0o077, 0)
                module._runner_aliases[directory].cleanup()
                shutil.rmtree(directory)


if __name__ == "__main__":
    unittest.main()
