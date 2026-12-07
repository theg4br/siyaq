# FastAPI translation service

SIYAQ exposes a FastAPI app on loopback port 8765 and an independent FastAPI
model worker on port 8766. Both run under Uvicorn. Only the worker imports
PyTorch and loads the checkpoint; the app forwards inference over HTTP.
Neither service starts training or changes datasets.

The custom HTML, JavaScript and CSS API explorer has been removed. FastAPI
now generates Swagger UI at `/docs`, ReDoc at `/redoc`, and the OpenAPI schema
at `/openapi.json`. The experimental model can produce incorrect translations;
HTTP 200 means inference completed, not that its output is accurate.

## Application boundary

All FastAPI-specific code lives in the top-level `app/` package, outside the
research source tree. The split follows FastAPI's official
[multiple-file application pattern](https://fastapi.tiangolo.com/tutorial/bigger-applications/)
using `APIRouter` and application factories:

```text
app/
├── __init__.py
├── gateway.py       # create_app(model_url): client lifecycle + gateway router
├── worker.py        # create_app(service): executor lifecycle + worker router
├── contracts.py     # Pydantic schemas, body limit and safe validation errors
├── proxy.py         # HTTP forwarding, timeout handling and retry headers
└── routes/
    ├── __init__.py
    ├── gateway.py   # Public /, /health, /model and /translate
    └── worker.py    # Worker /health, /model and /translate
```

`scripts/serve.py` imports `app.gateway` using the repository root only; it
does not add `src/` or import PyTorch. `scripts/serve_model.py` explicitly
constructs `evaluation.service.TranslationService` from `src/`, then injects
it into `app.worker`. The reusable service, greedy decoding and offline
evaluation remain in `src/evaluation/`, with no FastAPI dependency.

Routers hold endpoint declarations, not shared live model state. Client
sessions, the service, executor and in-flight future belong to each app's
lifespan/state. Separate app instances cannot block one another's inference.
Cancellation leaves the worker's running future reserved until completion;
shutdown waits for the executor. Existing URLs, payloads, bounds and two-process
launch commands are unchanged. The old `src/webapp` HTTP modules and
`src/evaluation/api.py` were removed, rather than retained as duplicate APIs.

## Installation and separate processes

Activate the project environment and install the pinned runtime dependencies:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

FastAPI 0.165.2 and Uvicorn 0.55.0 are direct runtime dependencies. HTTPX 0.29.0
is recorded separately in `requirements-dev.txt` for ASGI tests. The existing
aiohttp dependency remains for corpus streaming and HTTP client requests, not
as an HTTP server. No FastAPI optional bundle or new model library is needed.

Start the worker in one terminal with an explicit checkpoint:

```bash
source .venv/bin/activate
taskset -c 0 python scripts/serve_model.py \
  --checkpoint checkpoints/training_20261206T130814946135Z/step_0029600.pt \
  --port 8766
```

That is the selected step-29,600 checkpoint from the completed 30,000-update
run. It has lower validation NLL but still fails the reviewed basic translation
prompts; see [extended results](../../phases/model-development/extended-training-results.md).
Worker startup verifies the tokenizer and validated release identities.

Start the app in another terminal. It does not take a checkpoint argument:

```bash
source .venv/bin/activate
python scripts/serve.py --port 8765 --model-port 8766
```

Both services bind only to `127.0.0.1`, use one Uvicorn process and have no
automatic reload. Restarting the app does not reload model weights. To select
new weights, stop and restart only the worker with the new checkpoint path.
Use Ctrl+C in the corresponding launching terminal to stop either process.
Use `--device cpu` on the worker for CPU inference. CPU affinity is the existing
workaround for this machine's intermittent PyTorch clock assertion.

## Try translation in Swagger

Open `http://127.0.0.1:8765/docs`, expand `POST /translate`, click
**Try it out**, edit the JSON request and click **Execute**:

```json
{
  "text": "The committee approved the resolution.",
  "max_new_tokens": 32
}
```

Swagger shows the request, HTTP status and response body. The request schema
is generated from the same Pydantic model used for validation, including
the generation limit and example text. The default Swagger/ReDoc assets load
from CDNs, so those pages require browser internet access; the JSON API and
OpenAPI schema do not. This uses FastAPI's standard documentation UI, not a
replacement page maintained by the project.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Check worker readiness and busy status |
| GET | `/model` | Inspect checkpoint hash, completed steps, device and limits |
| POST | `/translate` | English-to-Arabic greedy inference |
| GET | `/docs` | Generated Swagger UI |
| GET | `/redoc` | Generated ReDoc |
| GET | `/openapi.json` | Generated OpenAPI request and response contracts |

Visiting `/` redirects to `/docs`. The worker also exposes its own FastAPI
documentation on port 8766, but use the app on 8765 for normal testing.
The app can serve documentation when the worker is stopped; JSON inference
endpoints return an explicit 503 instead of pretending that a model is loaded.

```bash
curl http://127.0.0.1:8765/health
curl http://127.0.0.1:8765/model
curl http://127.0.0.1:8765/translate \
  -H 'Content-Type: application/json' \
  -d '{"text":"The committee approved the resolution.","max_new_tokens":32}'
```

## Validation and resource limits

Input is a JSON object with only `text` and optional `max_new_tokens`.
Text must be non-blank, valid Unicode, at most 4,000 characters, and fit
the model's 256-token input capacity including BOS/EOS after normalization.
No token sequence is silently truncated. Generation accepts integers
1 through 128, defaults to 64, and must fit the loaded model's capacity.
Boolean token counts and unknown fields are rejected.

The 16 KiB body bound is enforced before parsing, including chunked input.
Only one worker inference call runs at a time, even if a client disconnects.
Concurrent calls return 503 with `Retry-After: 1`. The health route remains
available while model execution runs in the dedicated worker thread.

Pydantic validation errors and malformed JSON now return FastAPI-style
**422** with a `detail` list, replacing the previous interface's 400 for those
cases. Validation responses omit the submitted text. Model input/capacity
errors still return 400. Oversized bodies return 413; non-JSON content types
return 415. Unknown routes and unsupported methods use FastAPI's 404/405.
Inference failures return 500 and are logged worker-side.

The app forwards worker status codes and retry headers. Connection failure
returns 503; worker timeout returns 504, with a three-second health timeout
and a 120-second inference timeout. A gateway timeout does not cancel CUDA
execution already running in the worker.

The translation response includes generated text, fixed language direction,
token counts, checkpoint step and an experimental-quality warning.
`input_tokens` includes BOS/EOS; `generated_tokens` excludes the initial BOS.
`limit_reached` indicates that generation stopped without EOS at the bound.

## Verification and machine limits

The initial FastAPI replacement passed 61 tests. After the top-level `app/`
separation and resource-tool follow-up, all 84 project tests passed. Tests cover
typed requests and schema generation, worker serialization, invalid Unicode,
chunked body limits, app-to-worker forwarding, and worker-unavailable errors.
A cancelled-request regression verifies that the worker stays busy until
computation finishes while a second app remains independent. A fresh
subprocess confirms the gateway imports without adding `src/` and does not
load ML libraries. Both serving CLIs return help from outside the repository.
The earlier browser check verified generated Swagger UI; this refactor checked
the generated HTML/schema and live gateway-to-fixture-worker flow in tests,
without starting another research-model process.

On this 13 GiB RAM machine, running training, a loaded worker and CUDA
regression tests together caused severe memory/swap pressure. Run the heavy
tasks sequentially: finish tests, train without a loaded inference worker,
then start the worker with the chosen checkpoint. The lightweight FastAPI app
may remain running; its documentation stays usable while the worker is down.

This is a local development service with no authentication, TLS, public
deployment, browser CORS integration, batching or streamed generation.
Do not expose either process through a public tunnel or proxy.
The existing optional Triton warning about missing `Python.h` does not
establish compiled/JIT support; the verified path is eager inference.

The implementation follows the official FastAPI guides for
[automatic documentation](https://fastapi.tiangolo.com/tutorial/first-steps/)
and [lifespan resources](https://fastapi.tiangolo.com/advanced/events/).
