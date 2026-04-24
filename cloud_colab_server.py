"""
PrivacyPulse — Cloud Federated Aggregator (run in Google Colab)

This server is the "global model" aggregator. Local clients send model weights
and local metrics; the server performs an online FedAvg update and exposes
global training statistics + current global weights.

Run behind ngrok in Colab to make it globally reachable.
"""

from __future__ import annotations

import os
import time
import uuid
from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional, Tuple

import numpy as np
from flask import Flask, jsonify, request


def _now_ms() -> int:
    return int(time.time() * 1000)


def _as_float_list(arr: np.ndarray) -> list:
    return arr.astype(float).ravel().tolist()


def _parse_weights(payload: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    coef = np.array(payload.get("coef", []), dtype=float)
    intercept = np.array(payload.get("intercept", []), dtype=float)
    if coef.ndim == 1:
        coef = coef.reshape(1, -1)
    if intercept.ndim == 0:
        intercept = intercept.reshape(1)
    if coef.size == 0 or intercept.size == 0:
        raise ValueError("Missing `coef`/`intercept` weights.")
    if coef.shape[0] != 1 or intercept.shape[0] != 1:
        raise ValueError("This demo supports binary classification only (1 row coef, 1 intercept).")
    return coef, intercept


@dataclass
class GlobalState:
    task: str = "fraud"
    round: int = 0
    total_samples: int = 0
    coef: Optional[np.ndarray] = None
    intercept: Optional[np.ndarray] = None
    # rolling metrics (sample-weighted)
    acc: float = 0.0
    f1: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    last_update_ms: int = 0
    updates: int = 0

    def to_public(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "task": self.task,
            "round": self.round,
            "total_samples": self.total_samples,
            "global_metrics": {
                "accuracy": round(float(self.acc) * 100, 2) if self.total_samples else 0.0,
                "f1": round(float(self.f1) * 100, 2) if self.total_samples else 0.0,
                "precision": round(float(self.precision) * 100, 2) if self.total_samples else 0.0,
                "recall": round(float(self.recall) * 100, 2) if self.total_samples else 0.0,
            },
            "updates": self.updates,
            "last_update_ms": self.last_update_ms,
            "weights": None
            if self.coef is None
            else {
                "coef": _as_float_list(self.coef),
                "intercept": _as_float_list(self.intercept),
                "n_features": int(self.coef.shape[1]),
            },
        }


app = Flask(__name__)
STATE = GlobalState(task=os.environ.get("PP_TASK", "fraud"))
CLIENTS: Dict[str, Dict[str, Any]] = {}


@app.get("/health")
def health():
    return jsonify({"ok": True, "ts_ms": _now_ms()})


@app.post("/api/register")
def register():
    body = request.get_json(silent=True) or {}
    name = (body.get("name") or "client").strip()[:60]
    client_id = str(uuid.uuid4())
    CLIENTS[client_id] = {"name": name, "registered_ms": _now_ms()}
    return jsonify({"ok": True, "client_id": client_id})


@app.get("/api/global")
def get_global():
    return jsonify(STATE.to_public())


@app.post("/api/reset")
def reset():
    # Optional admin endpoint (no auth in this demo)
    global STATE
    body = request.get_json(silent=True) or {}
    task = (body.get("task") or "fraud").strip()
    STATE = GlobalState(task=task)
    return jsonify({"ok": True, "state": STATE.to_public()})


@app.post("/api/update")
def update():
    body = request.get_json(silent=True) or {}
    task = (body.get("task") or STATE.task).strip()
    n_samples = int(body.get("n_samples") or 0)
    if n_samples <= 0:
        return jsonify({"ok": False, "error": "`n_samples` must be > 0"}), 400

    try:
        coef, intercept = _parse_weights(body)
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400

    # Initialize weights on first update (or task change)
    if STATE.coef is None or task != STATE.task:
        STATE.task = task
        STATE.round = 0
        STATE.total_samples = 0
        STATE.coef = np.zeros_like(coef, dtype=float)
        STATE.intercept = np.zeros_like(intercept, dtype=float)
        STATE.acc = STATE.f1 = STATE.precision = STATE.recall = 0.0

    if coef.shape != STATE.coef.shape:
        return jsonify(
            {
                "ok": False,
                "error": f"Weight shape mismatch. Server expects coef {tuple(STATE.coef.shape)}, got {tuple(coef.shape)}",
            }
        ), 400

    # Online FedAvg: weighted running average by sample count
    prev_n = STATE.total_samples
    new_n = prev_n + n_samples
    w_prev = prev_n / new_n
    w_new = n_samples / new_n

    STATE.coef = (STATE.coef * w_prev) + (coef * w_new)
    STATE.intercept = (STATE.intercept * w_prev) + (intercept * w_new)

    # Weighted rolling metrics (reported by client on its local test)
    m = body.get("metrics") or {}
    acc = float(m.get("accuracy") or 0.0)
    f1 = float(m.get("f1") or 0.0)
    prec = float(m.get("precision") or 0.0)
    rec = float(m.get("recall") or 0.0)
    STATE.acc = (STATE.acc * w_prev) + (acc * w_new)
    STATE.f1 = (STATE.f1 * w_prev) + (f1 * w_new)
    STATE.precision = (STATE.precision * w_prev) + (prec * w_new)
    STATE.recall = (STATE.recall * w_prev) + (rec * w_new)

    STATE.total_samples = new_n
    STATE.updates += 1
    STATE.round += 1
    STATE.last_update_ms = _now_ms()

    # Return updated global weights to the client (broadcast)
    return jsonify(
        {
            "ok": True,
            "global": STATE.to_public(),
        }
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "4001"))
    app.run(host="0.0.0.0", port=port, debug=False)

