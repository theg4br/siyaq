# Local translation API

SIYAQ runs a browser-facing app separately from its model worker. The app
serves an interactive `/docs` page and forwards API requests over loopback HTTP;
only the worker imports PyTorch and loads the selected checkpoint. Neither
service trains the model or modifies data. The 10,000-step model
is undertrained: a successful HTTP response confirms inference works, not that
the translation is correct. Every translation response includes this warning.

## Start the model and app separately

From the project root, start the model worker in one terminal:

```bash
source .venv/bin/activate
taskset -c 0 python scripts/serve_model.py \
  --checkpoint checkpoints/training_20261206T120757425210Z/step_0010000.pt \
  --port 8766
```

Start the app in a second terminal. It does not take a checkpoint argument:

```bash
source .venv/bin/activate
python scripts/serve.py --port 8765 --model-port 8766
```

Open `http://127.0.0.1:8765/docs`. Enter English text, choose the generation
limit and click Translate. The page shows HTTP status, generated Arabic with
right-to-left direction, and the complete JSON response. Buttons also test
`GET /health` and `GET /model`. All page assets are local; no CDN, remote font
or browser package installation is needed. This is a custom API explorer,
not FastAPI or Swagger UI. Visiting `/` redirects to `/docs`.

The app's default port is 8765 because other local applications already occupy
8000 and 8001 on this machine. Both services bind only to `127.0.0.1`. Use
`--device cpu` on the model worker to select CPU inference; CUDA is preferred
when available. Worker startup loads the model once and verifies its tokenizer and
validated release identities. Invalid checkpoints fail before serving requests.
Use Ctrl+C in each launching terminal to stop that service independently.
Restarting the app does not reload model weights. CPU affinity is the existing
workaround for this machine's intermittent PyTorch clock assertion.

No dependency was added. The implementation uses the already-installed
`aiohttp` [web server interface](https://docs.aiohttp.org/en/stable/web_quickstart.html).
This service has no authentication, TLS, browser CORS integration, batch
inference, streaming response or generated OpenAPI schema. It is not a public
deployment. Do not expose it through a public tunnel or proxy.

## Endpoints

| Method | Path | Response |
|---|---|---|
| GET | `/health` | Process readiness, loaded model and busy flag |
| GET | `/model` | Checkpoint name/hash, completed steps, device, direction and limits |
| POST | `/translate` | Greedy English-to-Arabic translation and generation metadata |
| GET | `/docs` | Interactive browser explorer, available even if the worker is down |

Use port 8765 for the app. The same three JSON endpoints are available directly
on the worker at port 8766 for diagnostics; it does not serve the browser page.
The app returns 503 if the worker is unavailable and 504 on a worker timeout
(3 seconds for health, 120 seconds for other requests). Worker HTTP errors and
`Retry-After` headers are forwarded without turning them into successful results.

```bash
curl http://127.0.0.1:8765/health
curl http://127.0.0.1:8765/model
curl http://127.0.0.1:8765/translate \
  -H 'Content-Type: application/json' \
  -d '{"text":"The committee approved the resolution.","max_new_tokens":32}'
```

In Postman, select POST, set the URL to
`http://127.0.0.1:8765/translate`, choose Body then raw then JSON, and use:

```json
{
  "text": "The committee approved the resolution.",
  "max_new_tokens": 32
}
```

The response's `translation` field contains the generated text.
`checkpoint_steps` identifies the model's real-data training counter.
`input_tokens` includes BOS/EOS; `generated_tokens` excludes the initial BOS
and includes a generated EOS. `limit_reached` is true when decoding stopped
without EOS at the requested bound. No reference translation is supplied to
the model during inference.

## Input limits and errors

`text` must be non-empty, at most 4,000 characters, and fit the model's
256-token input capacity after normalization and tokenization, including
BOS/EOS. Oversized token sequences are rejected, never silently truncated.
`max_new_tokens` is optional, defaults to 64 and accepts integers 1 through
128 for the current model. Unknown JSON fields and Boolean token counts are
rejected. Provide English text; the model direction is fixed, not selectable.

The HTTP request body is limited to 16 KiB. Errors return a JSON `error` field:
400 for invalid JSON or input, 413 for an oversized body, 415 for a non-JSON
content type, 404 for unknown paths and 405 for unsupported methods. Only one
inference request runs at a time; another request receives 503 with
`Retry-After: 1`. The health endpoint remains responsive during inference.
A client disconnect does not allow another call to enter a still-running
model. Unexpected inference failures return 500 and are logged server-side.

## Verification on 6 December 2026

All 59 project tests passed, including HTTP tests for the response contract,
validation, body limits, generation bounds, busy-model handling, app-to-worker
forwarding, offline assets, and useful errors when the worker is down. A fresh
subprocess test verifies that importing the app does not load ML libraries.
Live CUDA requests to `/health`, `/model` and `/translate` succeeded with the
step-10,000 checkpoint; an empty text request correctly returned HTTP 400.
The checkpoint hash matched the recorded training artifact. A live browser
submission from `/docs` returned HTTP 200 through the separate app and worker.

The live request for "The committee approved the resolution." produced an
incorrect Arabic sentence, confirming that this checkpoint still needs
substantial training and independent quality evaluation. Do not use these
endpoints as evidence that translation quality is ready.

The live request also emitted the previously observed optional Triton
compiler warning about missing `Python.h`; eager inference nevertheless
returned HTTP 200. Compiled/JIT inference is not validated, and no system
headers or CUDA Toolkit were installed.
