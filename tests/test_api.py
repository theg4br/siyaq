"""HTTP contract and resource bounds using a deterministic inference double."""

import asyncio
import json
import sys
import threading
import unittest
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from evaluation.api import create_app, validate_request


class FakeService:
    max_length = 256
    info = {"completed_steps": 10000, "source_language": "en", "target_language": "ar"}

    def translate(self, text, max_new_tokens):
        if text == "too long":
            raise ValueError("Input exceeds model capacity")
        return {"translation": "fixture", "max_new_tokens": max_new_tokens}


class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.service = FakeService()
        self.client = TestClient(TestServer(create_app(self.service)))
        await self.client.start_server()

    async def asyncTearDown(self):
        await self.client.close()

    async def test_health_and_model(self):
        health = await self.client.get("/health")
        self.assertEqual(health.status, 200)
        self.assertEqual((await health.json())["model_loaded"], True)
        model = await self.client.get("/model")
        self.assertEqual((await model.json())["completed_steps"], 10000)

    async def test_translation(self):
        response = await self.client.post("/translate", json={"text": "Hello", "max_new_tokens": 20})
        self.assertEqual(response.status, 200)
        self.assertEqual(await response.json(), {"translation": "fixture", "max_new_tokens": 20})

    async def test_invalid_payloads(self):
        for body in (None, [], {}, {"text": " "}, {"text": 5}, {"text": "x", "unknown": 1},
                     {"text": "x", "max_new_tokens": True}, {"text": "x", "max_new_tokens": 129},
                     {"text": "x", "max_new_tokens": 0}, {"text": "x" * 4001}):
            with self.subTest(body=str(body)[:80]):
                response = await self.client.post("/translate", data=json.dumps(body),
                                                  headers={"Content-Type": "application/json"})
                self.assertEqual(response.status, 400)
        response = await self.client.post("/translate", json={"text": "too long"})
        self.assertEqual(response.status, 400)

    async def test_http_errors_and_size_bound(self):
        for method, path, options, status in (
            ("post", "/translate", {"data": "text"}, 415),
            ("post", "/translate", {"data": "{", "headers": {"Content-Type": "application/json"}}, 400),
            ("post", "/translate", {"json": {"text": "x" * 17000}}, 413),
            ("get", "/translate", {}, 405), ("get", "/missing", {}, 404)):
            response = await getattr(self.client, method)(path, **options)
            self.assertEqual(response.status, status)
            self.assertIn("error", await response.json())

    async def test_busy_model_rejects_concurrent_inference_but_health_responds(self):
        entered, release = threading.Event(), threading.Event()

        def slow_translate(text, tokens):
            entered.set()
            release.wait(timeout=5)
            return {"translation": "fixture"}

        self.service.translate = slow_translate
        first = asyncio.create_task(self.client.post("/translate", json={"text": "first"}))
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 3))
            second = await self.client.post("/translate", json={"text": "second"})
            self.assertEqual(second.status, 503)
            health = await self.client.get("/health")
            self.assertTrue((await health.json())["busy"])
        finally:
            release.set()
            response = await first
            await response.read()

    def test_generation_bound_uses_model_capacity(self):
        self.assertEqual(validate_request({"text": "hello"}, 12), ("hello", 11))
        with self.assertRaises(ValueError):
            validate_request({"text": "hello", "max_new_tokens": 12}, 12)


if __name__ == "__main__":
    unittest.main()
