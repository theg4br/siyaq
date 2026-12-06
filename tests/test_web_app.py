"""The browser app serves local assets and proxies to an independent model worker."""

import subprocess
import sys
import unittest
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from evaluation.api import create_app as create_worker
from webapp.app import create_app


class ServiceDouble:
    max_length = 256
    info = {"completed_steps": 10000, "device": "fixture"}

    def translate(self, text, max_new_tokens):
        return {"translation": text, "generated_tokens": max_new_tokens}


class WebAppTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.worker = TestServer(create_worker(ServiceDouble()))
        await self.worker.start_server()
        self.client = TestClient(TestServer(create_app(str(self.worker.make_url("/")))))
        await self.client.start_server()

    async def asyncTearDown(self):
        await self.client.close()
        await self.worker.close()

    async def test_root_docs_and_offline_assets(self):
        root = await self.client.get("/", allow_redirects=False)
        self.assertEqual(root.status, 302)
        self.assertEqual(root.headers["Location"], "/docs")
        for path, content_type in (("/docs", "text/html"), ("/docs/", "text/html"),
                                   ("/docs/docs.js", "text/javascript"), ("/docs/docs.css", "text/css")):
            response = await self.client.get(path)
            self.assertEqual(response.status, 200)
            self.assertEqual(response.content_type, content_type)
            self.assertIn("script-src 'self'", response.headers["Content-Security-Policy"])
            content = await response.text()
            self.assertNotIn("https://", content)
        html = await (await self.client.get("/docs")).text()
        self.assertIn('id="translate-form"', html)
        self.assertIn('dir="rtl"', html)
        self.assertIn("translations may be incorrect", html)
        response = await self.client.get("/docs/other.txt")
        self.assertEqual(response.status, 404)

    async def test_health_model_and_translation_reach_worker(self):
        health = await self.client.get("/health")
        self.assertTrue((await health.json())["model_loaded"])
        model = await self.client.get("/model")
        self.assertEqual((await model.json())["device"], "fixture")
        response = await self.client.post("/translate", json={"text": "Hello", "max_new_tokens": 12})
        self.assertEqual(response.status, 200)
        self.assertEqual(await response.json(), {"translation": "Hello", "generated_tokens": 12})

    async def test_worker_validation_is_preserved(self):
        response = await self.client.post("/translate", json={"text": ""})
        self.assertEqual(response.status, 400)
        self.assertIn("error", await response.json())
        response = await self.client.post("/translate", data="plain text")
        self.assertEqual(response.status, 415)
        response = await self.client.get("/translate")
        self.assertEqual(response.status, 405)
        self.assertIn("POST", response.headers["Allow"])

    async def test_gateway_rejects_oversized_body(self):
        response = await self.client.post("/translate", json={"text": "x" * 17000})
        self.assertEqual(response.status, 413)
        self.assertIn("error", await response.json())

    async def test_docs_work_when_worker_is_down(self):
        client = TestClient(TestServer(create_app("http://127.0.0.1:0")))
        await client.start_server()
        try:
            self.assertEqual((await client.get("/docs")).status, 200)
            for path in ("/health", "/model"):
                response = await client.get(path)
                self.assertEqual(response.status, 503)
                self.assertIn("unavailable", (await response.json())["error"])
        finally:
            await client.close()

    def test_app_import_does_not_load_ml_libraries(self):
        command = [sys.executable, "-c", "import sys; sys.path.insert(0,'src'); "
                   "from webapp.app import create_app; "
                   "assert not {'torch', 'sentencepiece', 'models.transformer'} & set(sys.modules)"]
        subprocess.run(command, cwd=ROOT, check=True, capture_output=True, timeout=10)


if __name__ == "__main__":
    unittest.main()
