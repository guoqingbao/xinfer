"""Opt-in GPU test with the first adapter named 'terse'.

Start the server as documented in docs/lora.md. No model downloads or server
changes are made by this test. Run against an idle server with greedy sampling.
"""

import json
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from urllib.error import HTTPError
from urllib.request import Request, urlopen


URL = os.environ.get("XINFER_LORA_TEST_URL", "").rstrip("/")
SECOND = os.environ.get("XINFER_LORA_TEST_SECOND")


def request(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = Request(URL + path, data, {"Content-Type": "application/json"})
    with urlopen(req, timeout=90) as response:
        return json.load(response)


@unittest.skipUnless(URL, "set XINFER_LORA_TEST_URL to run against a LoRA server")
class LoraServingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        models = request("/models")["data"]
        cls.base = models[0]["id"]
        cls.adapter = cls.base + ":terse"
        cls.models = {model["id"]: model for model in models}

    def complete(self, model, prompt, max_tokens=96):
        response = request(
            "/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "top_k": 1,
                "max_tokens": max_tokens,
                "thinking": False,
                "stream": False,
            },
        )
        self.assertEqual(response["model"], model)
        return response["choices"][0]["message"]["content"]

    @unittest.skipUnless(SECOND, "set XINFER_LORA_TEST_SECOND to a second adapter name")
    def test_concurrent_adapter_selection(self):
        first, second = self.adapter, f"{self.base}:{SECOND}"
        self.assertEqual(self.models[second]["parent"], self.base)
        prompt = os.environ.get(
            "XINFER_LORA_TEST_PROMPT",
            "Write a Python function for binary search, with no explanation.",
        )
        start = Barrier(4, timeout=10)

        def submit(name):
            start.wait()
            return self.complete(name, prompt, 32)

        with ThreadPoolExecutor(max_workers=4) as pool:
            # Use the same concurrency for controls. FP8 output can change with batch size.
            controls = {name: set(pool.map(submit, [name] * 4)) for name in (first, second)}
            self.assertTrue(controls[first].isdisjoint(controls[second]), "choose distinguishable adapters")
            for names in ((first, second, second, first), (second, first, first, second)):
                for name, output in zip(names, pool.map(submit, names)):
                    self.assertIn(output, controls[name])

    def test_selection_and_isolation(self):
        self.assertEqual(self.models[self.adapter]["parent"], self.base)
        changed = []
        for prompt in (
            "Write a Python function for binary search, with no explanation.",
            "Implement an LRU cache in Python.",
            "A function in Rust implementing a ring buffer.",
        ):
            base = self.complete(self.base, prompt)
            adapted = self.complete(self.adapter, prompt)
            self.assertTrue(base and adapted)
            self.assertEqual(base, self.complete(self.base, prompt))
            self.assertEqual(adapted, self.complete(self.adapter, prompt))
            if base != adapted:
                changed.append(prompt)
        self.assertTrue(changed, "adapter had no observable effect on any probe")

    def test_invalid_requests(self):
        for suffix in (":terse+terse", ":terse+", ":missing"):
            with self.subTest(suffix=suffix), self.assertRaises(HTTPError) as error:
                self.complete(self.base + suffix, "hello")
            self.assertEqual(error.exception.code, 422)
        with self.assertRaises(HTTPError) as error:
            request("/embeddings", {"model": self.adapter, "input": "hello"})
        self.assertEqual(error.exception.code, 422)


if __name__ == "__main__":
    unittest.main()
