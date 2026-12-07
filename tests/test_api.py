"""FastAPI worker contracts, bounded requests and cancellation-safe inference."""

import asyncio
import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.worker import create_app
from http_helpers import asgi_client


class FakeService:
    max_length = 256
    info = {"project": "SIYAQ", "checkpoint": "fixture.pt", "checkpoint_sha256": "fixture",
            "completed_steps": 10000, "device": "fixture", "source_language": "en",
            "target_language": "ar", "max_input_tokens": 256, "max_new_tokens": 128,
            "decoding": "greedy", "warning": "Experimental fixture"}

    def translate(self, text, max_new_tokens):
        if text == "too long":
            raise ValueError("Input exceeds model capacity")
        return {"translation": "fixture", "source_language": "en", "target_language": "ar",
                "input_tokens": 3, "generated_tokens": max_new_tokens, "limit_reached": True,
                "checkpoint_steps": 10000, "warning": "Experimental fixture"}


class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.service = FakeService()
        self.context = asgi_client(create_app(self.service))
        self.client = await self.context.__aenter__()

    async def asyncTearDown(self):
        await self.context.__aexit__(None, None, None)

    async def test_health_and_model(self):
        health = await self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertTrue(health.json()["model_loaded"])
        model = await self.client.get("/model")
        self.assertEqual(model.json()["completed_steps"], 10000)

    async def test_translation(self):
        response = await self.client.post("/translate", json={"text": "Hello", "max_new_tokens": 20})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["translation"], "fixture")
        self.assertEqual(response.json()["generated_tokens"], 20)

    async def test_invalid_payloads(self):
        for body in ([], {}, {"text": " "}, {"text": 5}, {"text": "x", "unknown": 1},
                     {"text": "x", "max_new_tokens": True}, {"text": "x", "max_new_tokens": 129},
                     {"text": "x", "max_new_tokens": 0}, {"text": "x" * 4001}):
            with self.subTest(body=str(body)[:80]):
                response = await self.client.post("/translate", json=body)
                self.assertEqual(response.status_code, 422)
                self.assertIn("detail", response.json())
        response = await self.client.post("/translate", json={"text": "too long"})
        self.assertEqual(response.status_code, 400)

    async def test_http_errors_and_size_bound(self):
        for method, path, options, status in (
            ("post", "/translate", {"content": "text"}, 415),
            ("post", "/translate", {"content": "{", "headers": {"Content-Type": "application/json"}}, 422),
            ("post", "/translate", {"json": {"text": "x" * 17000}}, 413),
            ("get", "/translate", {}, 405), ("get", "/missing", {}, 404)):
            response = await getattr(self.client, method)(path, **options)
            self.assertEqual(response.status_code, status)
            self.assertTrue(response.json())

    async def test_busy_model_rejects_concurrent_inference_but_health_responds(self):
        entered, release = threading.Event(), threading.Event()
        original = self.service.translate

        def slow_translate(text, tokens):
            entered.set()
            release.wait(timeout=5)
            return original(text, tokens)

        self.service.translate = slow_translate
        first = asyncio.create_task(self.client.post("/translate", json={"text": "first"}))
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 3))
            second = await self.client.post("/translate", json={"text": "second"})
            self.assertEqual(second.status_code, 503)
            self.assertEqual(second.headers["Retry-After"], "1")
            health = await self.client.get("/health")
            self.assertTrue(health.json()["busy"])
        finally:
            release.set()
            await first

    async def test_generation_bound_uses_model_capacity(self):
        self.service.max_length = 12
        response = await self.client.post("/translate", json={"text": "hello", "max_new_tokens": 12})
        self.assertEqual(response.status_code, 400)

    async def test_cancelled_request_keeps_worker_busy_and_other_app_is_independent(self):
        entered, release = threading.Event(), threading.Event()
        original = self.service.translate

        def slow_translate(text, tokens):
            entered.set()
            release.wait(timeout=5)
            return original(text, tokens)

        self.service.translate = slow_translate
        first = asyncio.create_task(self.client.post("/translate", json={"text": "first"}))
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 3))
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first
            self.assertTrue((await self.client.get("/health")).json()["busy"])
            self.assertEqual((await self.client.post("/translate", json={"text": "second"})).status_code, 503)
            async with asgi_client(create_app(FakeService())) as other:
                self.assertFalse((await other.get("/health")).json()["busy"])
                self.assertEqual((await other.post("/translate", json={"text": "independent"})).status_code, 200)
        finally:
            release.set()
            await asyncio.gather(first, return_exceptions=True)

    async def test_invalid_unicode_has_safe_validation_response(self):
        response = await self.client.post("/translate", content='{"text":"\\ud800"}',
                                          headers={"Content-Type": "application/json"})
        self.assertEqual(response.status_code, 422)
        self.assertNotIn("input", response.json()["detail"][0])

    async def test_chunked_body_is_bounded(self):
        async def chunks():
            for _ in range(20):
                yield b"x" * 1024
        response = await self.client.post("/translate", content=chunks(),
                                          headers={"Content-Type": "application/json"})
        self.assertEqual(response.status_code, 413)


if __name__ == "__main__":
    unittest.main()
