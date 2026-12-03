"""FastAPI entry point: run a local comparison and retrieve the saved report."""
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import sqlite3
from threading import Lock
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .core import Demo, GGUF, LABELS, PROMPT, Policy, decide, evaluate_model

DATA = Path(__file__).resolve().parents[1] / "data" / "tickets.json"
LOG = logging.getLogger(__name__)

class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    min_accuracy: float = Field(default=.80, ge=0, le=1)
    max_accuracy_drop: float = Field(default=.05, ge=0, le=1)
    max_p95_ms: float | None = Field(default=None, gt=0)

def create_app(db_path=None, adapter_factory=None):
    db = Path(db_path or os.getenv("EVAL_DB", "runs.sqlite3"))
    raw = DATA.read_bytes()
    cases = json.loads(raw)
    sets_ok = (len(cases) == 30 and len({c["id"] for c in cases}) == 30
               and all(sum(c["label"] == x for c in cases) == 10 for x in LABELS)
               and all(isinstance(c["ticket"], str) and c["ticket"].strip() for c in cases))
    if not sets_ok:
        raise ValueError("Benchmark must contain 30 distinct cases, 10 per label.")
    lock = Lock()
    mode = "test" if adapter_factory else os.getenv("EVAL_MODE", "demo")
    if mode not in {"test", "demo", "gguf"}:
        raise ValueError("EVAL_MODE must be demo or gguf.")

    def connection():
        return closing(sqlite3.connect(db))

    with connection() as conn, conn:
        conn.execute("CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, report TEXT NOT NULL)")

    def adapter(role):
        if adapter_factory:
            return adapter_factory(role)
        if mode == "demo":
            return Demo(candidate=role == "candidate")
        path = os.getenv("EVAL_" + role.upper() + "_GGUF")
        if not path or not Path(path).is_file():
            raise ValueError("Configure both local GGUF file paths.")
        return GGUF(Path(path), int(os.getenv("EVAL_THREADS", "4")))

    app = FastAPI(title="EvalGate", version="0.1.0",
                  description="Local paired AI benchmarking. Demo results are not real model performance.")

    @app.get("/health")
    def health():
        return {"status": "ok", "mode": mode, "dataset_cases": len(cases)}

    @app.post("/runs", status_code=201)
    def run(request: RunRequest):
        if not lock.acquire(blocking=False):
            raise HTTPException(409, "An evaluation is already running.")
        try:
            scores = {}
            for role in ("baseline", "candidate"):
                engine = adapter(role)
                try:
                    scores[role] = evaluate_model(cases, engine)
                    scores[role]["model_fingerprint"] = engine.fingerprint
                finally:
                    engine.close()
            policy = Policy(**request.model_dump())
            first = scores["baseline"]["cases"]
            second = scores["candidate"]["cases"]
            report = {
                "id": str(uuid4()), "created_at": datetime.now(timezone.utc).isoformat(),
                "mode": mode, "dataset_sha256": hashlib.sha256(raw).hexdigest(),
                "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
                "policy": asdict(policy), **scores,
                "regressions": [a["case_id"] for a,b in zip(first, second)
                                if a["expected"] == a["prediction"] and b["expected"] != b["prediction"]],
                "gate": decide(scores["baseline"]["metrics"], scores["candidate"]["metrics"], policy)
            }
            with connection() as conn, conn:
                conn.execute("INSERT INTO runs VALUES (?, ?)", (report["id"], json.dumps(report)))
            return report
        except Exception as exc:
            LOG.exception("Evaluation failed")
            raise HTTPException(503, "Evaluation failed; check local model configuration and server logs.") from exc
        finally:
            lock.release()

    @app.get("/runs/{run_id}")
    def result(run_id: UUID):
        with connection() as conn:
            row = conn.execute("SELECT report FROM runs WHERE id = ?", (str(run_id),)).fetchone()
        if not row:
            raise HTTPException(404, "Run not found.")
        return json.loads(row[0])

    return app
