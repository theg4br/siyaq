# Separate FastAPI application, 7 December 2026

At the owner's request, HTTP code was moved out of the research tree into top-level `app/`. Both gateway and worker now use small application factories and explicit `APIRouter` modules. Shared schemas/request bounds live in `app/contracts.py`; the gateway's HTTP transport lives in `app/proxy.py`. See the [application map](../../features/inference/local-api.md#application-boundary).

The old `src/webapp/app.py`, `src/webapp/contracts.py` and `src/evaluation/api.py` are replaced, not kept as duplicate entry points. Their previous versions remain recoverable from Git. No data, checkpoint, model code or dataset-reader code was removed. The research inference service and greedy decoder remain reusable under `src/evaluation/` without FastAPI imports.

## Preserved behavior

- `python scripts/serve.py` starts the model-free gateway on loopback port 8765.
- `python scripts/serve_model.py --checkpoint PATH` starts the separate model worker on loopback port 8766.
- Swagger, ReDoc, OpenAPI, routes, JSON contracts, request bounds and proxy errors are unchanged.
- Each worker owns its executor and in-flight future; cancellation does not allow overlapping inference.
- The gateway can serve documentation when the worker is unavailable and imports without ML libraries or a `src/` path injection.
- The serving CLIs add their own explicit import roots and work when invoked by absolute path from another directory.

## Verification and publication

All 84 project tests passed after the refactor, including request validation, chunked bounds, generated schema, cancellation/busy behavior, independent worker instances and a live gateway-to-fixture-worker HTTP flow. No research checkpoint was loaded into a new serving process for these tests. No model promotion or long training campaign was performed.

The owner explicitly requested commits and incremental pushes to `origin` on the existing `dev` branch. Only tracked project code, tests, documentation and attributed figures are published. Processed/raw corpus files, model weights, virtual environment, logs and local pilot reports remain ignored. No force push, branch deletion or remote repository creation is required.
