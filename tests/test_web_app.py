"""FastAPI gateway, generated Swagger/OpenAPI and independent model worker."""

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from evaluation.api import create_app as create_worker
from http_helpers import asgi_client, live_worker
from test_api import FakeService
from webapp.app import create_app


class WebAppTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.worker_context = live_worker(create_worker(FakeService()))
        self.worker_url = await self.worker_context.__aenter__()
        self.context = asgi_client(create_app(self.worker_url))
        self.client = await self.context.__aenter__()

    async def asyncTearDown(self):
        await self.context.__aexit__(None, None, None)
        await self.worker_context.__aexit__(None, None, None)

    async def test_root_swagger_and_generated_schema(self):
        root = await self.client.get("/", follow_redirects=False)
        self.assertEqual(root.status_code, 302)
        self.assertEqual(root.headers["Location"], "/docs")
        docs = await self.client.get("/docs")
        self.assertEqual(docs.status_code, 200)
        self.assertIn("SwaggerUIBundle", docs.text)
        schema = (await self.client.get("/openapi.json")).json()
        self.assertEqual(set(schema["paths"]), {"/health", "/model", "/translate"})
        operation = schema["paths"]["/translate"]["post"]
        self.assertIn("requestBody", operation)
        request = schema["components"]["schemas"]["TranslationRequest"]
        self.assertEqual(request["properties"]["max_new_tokens"]["maximum"], 128)
        self.assertFalse(request["additionalProperties"])
        self.assertEqual((await self.client.get("/docs/docs.js")).status_code, 404)
        self.assertFalse((ROOT / "src/webapp/static/docs.html").exists())

    async def test_health_model_and_translation_reach_worker(self):
        self.assertTrue((await self.client.get("/health")).json()["model_loaded"])
        self.assertEqual((await self.client.get("/model")).json()["device"], "fixture")
        response = await self.client.post("/translate", json={"text": "Hello", "max_new_tokens": 12})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["translation"], "fixture")

    async def test_validation_and_model_capacity_errors(self):
        self.assertEqual((await self.client.post("/translate", json={"text": ""})).status_code, 422)
        self.assertEqual((await self.client.post("/translate", json={"text": "too long"})).status_code, 400)
        self.assertEqual((await self.client.post("/translate", content="plain text")).status_code, 415)
        response = await self.client.get("/translate")
        self.assertEqual(response.status_code, 405)
        self.assertIn("POST", response.headers["Allow"])

    async def test_gateway_rejects_oversized_body(self):
        response = await self.client.post("/translate", json={"text": "x" * 17000})
        self.assertEqual(response.status_code, 413)

    async def test_docs_work_when_worker_is_down(self):
        async with asgi_client(create_app("http://127.0.0.1:0")) as client:
            self.assertEqual((await client.get("/docs")).status_code, 200)
            for path in ("/health", "/model"):
                response = await client.get(path)
                self.assertEqual(response.status_code, 503)
                self.assertIn("unavailable", response.json()["error"])

    def test_app_import_does_not_load_ml_libraries(self):
        command = [sys.executable, "-c", "import sys; sys.path.insert(0,'src'); "
                   "from webapp.app import create_app; "
                   "assert not {'torch', 'sentencepiece', 'models.transformer'} & set(sys.modules)"]
        subprocess.run(command, cwd=ROOT, check=True, capture_output=True, timeout=10)


if __name__ == "__main__":
    unittest.main()
