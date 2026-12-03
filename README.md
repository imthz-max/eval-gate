# EvalGate: AI evaluation and release gate

A small FastAPI backend that gives two local models the same 30 labeled support
tickets. It measures accuracy, macro-F1, invalid outputs, and per-model p95
latency; records cases that regressed; and returns a pass/block decision.
It uses exact labels, not another LLM as a judge.

## Quick demo, no model download

Use Python 3.11 or newer and run these commands in the extracted project:

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements-dev.txt
    python -m pytest -q
    python -m uvicorn evalgate.api:create_app --factory --host 127.0.0.1 --port 8000

In another terminal:

    curl -X POST http://127.0.0.1:8000/runs -H 'Content-Type: application/json' -d '{}'

Open http://127.0.0.1:8000/docs for Swagger. Use GET /runs/{id} to
read a saved report after the server restarts. The default **demo** uses two
deterministic rule sets, not AI models. The candidate deliberately misroutes
some billing tickets so you can see the release gate block it.

## Run two real local models

Install a compatible CPU build of [llama-cpp-python](https://github.com/abetlen/llama-cpp-python)
in the virtual environment. For example, where its official CPU wheels are
available:

    python -m pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu

Download GGUF model files you trust. The cloud smoke test uses the Q4_K_M builds of
[Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF)
as baseline and
[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF)
as candidate.

    export EVAL_MODE=gguf
    export EVAL_BASELINE_GGUF=/absolute/path/to/baseline.gguf
    export EVAL_CANDIDATE_GGUF=/absolute/path/to/candidate.gguf
    python -m uvicorn evalgate.api:create_app --factory --host 127.0.0.1 --port 8000

Repeat POST /runs. The two models run sequentially on CPU and use no API keys.
Only model paths supplied by the server operator are used. Run one server worker
for this version. Environment options: EVAL_THREADS (default 4), EVAL_DB
(default runs.sqlite3).

## Gate policy

Default thresholds: candidate accuracy at least 80%, at most 5 percentage
points worse than baseline. Optionally pass max_p95_ms in the POST body to
enforce a latency limit. Reports persist the policy, per-case outcomes, and
hashes of the data, prompt, and local weights for reproducibility.

Latency measures in-process inference on this machine, not model load or
production throughput; one initial warm-up effect per model can still matter.
The 30 cases are synthetic, so a pass is evidence for this benchmark only.
The API does not deploy anything. Do not expose it publicly as-is: it binds
to loopback, has no authentication, and the comparison runs synchronously.

## Next portfolio milestone

Add a real labeled holdout dataset, a durable background queue and status
endpoint, and a CI job that fails on a blocked evaluation. Keep this starter
small enough that a reviewer can run the demo in a single sitting.

## Verified cloud smoke test

The example in `examples/cloud-run.json` was produced through the actual HTTP
API and read back from SQLite. It used two real Qwen models on CPU with no keys.
The baseline got **28/30 (93.3%)** and the candidate **16/30 (53.3%)**.
The candidate's p95 was about **162 ms** versus **259 ms** on this one run.
The gate blocked the more error-prone candidate despite the speed improvement.
These are smoke-test results for this synthetic dataset, not general model scores.
