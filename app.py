"""
PrivacyPulse — Privacy-Preserving ML Platform
Flask app with login, DP dashboard, FL dashboard.
"""
from flask import (Flask, render_template, request, jsonify,
                   redirect, url_for, session, flash)
from functools import wraps
from werkzeug.security import generate_password_hash, check_password_hash
import os, json
import time
import numpy as np
import requests

from utils.preprocess import load_and_preprocess, get_checksum
from utils.dp_trainer  import (train_dp_model, baseline_model,
                                epsilon_sweep, model_inversion_demo,
                                noise_feature_impact)
from utils.fl_trainer  import federated_train, model_inversion_risks

from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

app = Flask(__name__)
app.secret_key = "privacypulse_2025_xK9#mL$vN"

DATA_PATH = os.path.join("data", "Fraudulent_E-Commerce_Transaction_Data.csv")

# ── Hard-coded demo users (in prod use a real DB) ─────────────────────
USERS = {
    "analyst":  generate_password_hash("privacy123"),
    "admin":    generate_password_hash("pulse@2025"),
    "demo":     generate_password_hash("demo1234"),
}

# ── Global cache ──────────────────────────────────────────────────────
_DATA      = None
_DP_FRAUD  = None
_DP_RET    = None

# ── Cloud FL (ngrok/Colab) ─────────────────────────────────────────────
_CLOUD_URL = os.environ.get("PP_CLOUD_URL", "").strip().rstrip("/")
_CLOUD_CLIENT_ID = os.environ.get("PP_CLIENT_ID", "").strip()
_CLOUD_LAST_GLOBAL = None  # latest response from cloud /api/global (incl weights)

def get_data():
    global _DATA
    if _DATA is None:
        if not os.path.exists(DATA_PATH):
            return None, "CSV not found in data/ folder."
        _DATA = load_and_preprocess(DATA_PATH)
    return _DATA, None


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -50, 50)
    return 1.0 / (1.0 + np.exp(-z))


def _cloud_get(path: str, timeout_s: float = 8.0):
    if not _CLOUD_URL:
        raise RuntimeError("Cloud URL not set. Set it in FL dashboard (Cloud section) first.")
    url = _CLOUD_URL + path
    r = requests.get(url, timeout=timeout_s)
    try:
        return r.status_code, r.json()
    except Exception:
        body = (r.text or "").strip()
        snippet = body[:280].replace("\n", " ")
        raise RuntimeError(f"Cloud returned non-JSON (HTTP {r.status_code}): {snippet or '[empty response]'}")


def _cloud_post(path: str, payload: dict, timeout_s: float = 12.0):
    if not _CLOUD_URL:
        raise RuntimeError("Cloud URL not set. Set it in FL dashboard (Cloud section) first.")
    url = _CLOUD_URL + path
    r = requests.post(url, json=payload, timeout=timeout_s)
    try:
        return r.status_code, r.json()
    except Exception:
        body = (r.text or "").strip()
        snippet = body[:280].replace("\n", " ")
        raise RuntimeError(f"Cloud returned non-JSON (HTTP {r.status_code}): {snippet or '[empty response]'}")


def _ensure_cloud_client_id():
    global _CLOUD_CLIENT_ID
    if _CLOUD_CLIENT_ID:
        return _CLOUD_CLIENT_ID
    st, d = _cloud_post("/api/register", {"name": f"privacypulse-{os.getpid()}"})
    if st >= 400 or not d.get("ok"):
        raise RuntimeError(d.get("error") or "Cloud register failed.")
    _CLOUD_CLIENT_ID = d["client_id"]
    return _CLOUD_CLIENT_ID


def _local_train_one_step(data: dict, task: str, n_epochs: int = 1, max_samples: int = 25000):
    """
    Local client-side training (lightweight): SGD logistic regression on local data.
    Returns (coef, intercept, metrics, n_samples_used)
    """
    X_tr = data["X_train"]
    y_tr = data[f"y_{task}_train"]
    X_te = data["X_test"]
    y_te = data[f"y_{task}_test"]

    if max_samples and X_tr.shape[0] > max_samples:
        idx = np.random.choice(X_tr.shape[0], size=max_samples, replace=False)
        X_tr = X_tr[idx]
        y_tr = y_tr[idx]

    clf = SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=1, tol=None, random_state=42)
    classes = np.array([0, 1], dtype=int)
    for _ in range(max(1, int(n_epochs))):
        clf.partial_fit(X_tr, y_tr, classes=classes)

    proba = clf.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_te, pred)),
        "f1": float(f1_score(y_te, pred, zero_division=0)),
        "precision": float(precision_score(y_te, pred, zero_division=0)),
        "recall": float(recall_score(y_te, pred, zero_division=0)),
    }
    return clf.coef_.astype(float), clf.intercept_.astype(float), metrics, int(X_tr.shape[0])


def _maybe_add_local_dp_noise(coef: np.ndarray, intercept: np.ndarray, epsilon: float) -> tuple[np.ndarray, np.ndarray]:
    eps = max(0.05, float(epsilon))
    # Simple demo noise: Laplace scale inversely proportional to epsilon.
    scale = 0.08 / eps
    ncoef = coef + np.random.laplace(loc=0.0, scale=scale, size=coef.shape)
    nint = intercept + np.random.laplace(loc=0.0, scale=scale, size=intercept.shape)
    return ncoef, nint

# ── Auth helpers ──────────────────────────────────────────────────────
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("user"):
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated

# ── Auth routes ───────────────────────────────────────────────────────
@app.route("/login", methods=["GET","POST"])
def login():
    if session.get("user"):
        return redirect(url_for("index"))
    error = None
    if request.method == "POST":
        u = request.form.get("username","").strip().lower()
        p = request.form.get("password","")
        if u in USERS and check_password_hash(USERS[u], p):
            session["user"] = u
            session["role"] = "admin" if u == "admin" else "analyst"
            return redirect(url_for("index"))
        error = "Invalid credentials. Try: analyst / privacy123"
    return render_template("login.html", error=error)

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

# ── Pages ─────────────────────────────────────────────────────────────
@app.route("/")
@login_required
def index():
    return render_template("index.html", user=session["user"])

@app.route("/dp")
@login_required
def dp_page():
    return render_template("dp_dashboard.html", user=session["user"])

@app.route("/fl")
@login_required
def fl_page():
    return render_template("fl_dashboard.html", user=session["user"])

# ── API: pre-load info (called on page load — data already in memory) ──
@app.route("/api/info", methods=["GET"])
@login_required
def api_info():
    data, err = get_data()
    if err:
        return jsonify({"ok": False, "error": err}), 400
    chk = get_checksum(DATA_PATH) if os.path.exists(DATA_PATH) else "N/A"
    return jsonify({
        "ok": True,
        "n_samples":   data["n_samples"],
        "fraud_rate":  round(data["fraud_rate"]*100, 2),
        "return_rate": round(data["return_rate"]*100, 2),
        "n_features":  len(data["feature_cols"]),
        "features":    data["feature_cols"],
        "checksum":    chk[:24]+"…",
    })

# ── API: DP train ─────────────────────────────────────────────────────
@app.route("/api/dp/train", methods=["POST"])
@login_required
def api_dp_train():
    global _DP_FRAUD, _DP_RET
    data, err = get_data()
    if err: return jsonify({"ok":False,"error":err}),400
    body = request.get_json() or {}
    eps   = float(body.get("epsilon",1.0))
    noise = body.get("noise_type","gaussian")

    mf, metr_f, grad_f, priv_f = train_dp_model(
        data["X_train"], data["y_fraud_train"],
        data["X_test"],  data["y_fraud_test"], epsilon=eps, noise_type=noise)
    _DP_FRAUD = mf

    mr, metr_r, grad_r, priv_r = train_dp_model(
        data["X_train"], data["y_return_train"],
        data["X_test"],  data["y_return_test"], epsilon=eps, noise_type=noise)
    _DP_RET = mr

    base_f = baseline_model(data["X_train"], data["y_fraud_train"],
                             data["X_test"],  data["y_fraud_test"])
    base_r = baseline_model(data["X_train"], data["y_return_train"],
                             data["X_test"],  data["y_return_test"])
    sweep      = epsilon_sweep(data["X_train"], data["y_fraud_train"],
                               data["X_test"],  data["y_fraud_test"], noise_type=noise)
    inversion  = model_inversion_demo(eps)
    feat_noise = noise_feature_impact(eps)

    return jsonify({
        "ok": True,
        "fraud":      {"dp":metr_f,"baseline":base_f,"gradient_log":grad_f,"privacy":priv_f},
        "return":     {"dp":metr_r,"baseline":base_r,"gradient_log":grad_r,"privacy":priv_r},
        "sweep":      sweep,
        "inversion":  inversion,
        "feat_noise": feat_noise,
    })

# ── API: DP predict ───────────────────────────────────────────────────
@app.route("/api/dp/predict", methods=["POST"])
@login_required
def api_dp_predict():
    global _DP_FRAUD, _DP_RET
    data, err = get_data()
    if err: return jsonify({"ok":False,"error":err}),400
    if _DP_FRAUD is None:
        return jsonify({"ok":False,"error":"Train the DP model first."}),400
    body = request.get_json() or {}
    try:
        raw = np.array([[float(body.get("amount",100)),
                         float(body.get("age",30)),
                         float(body.get("quantity",1)),
                         float(body.get("account_age",365)),
                         float(body.get("category_enc",0)),
                         float(body.get("payment_enc",0)),
                         float(body.get("device_enc",0)),
                         float(body.get("location_enc",0))]])
        nf = data["X_train"].shape[1]
        if raw.shape[1] < nf: raw = np.hstack([raw, np.zeros((1, nf-raw.shape[1]))])
        elif raw.shape[1] > nf: raw = raw[:,:nf]
        x = data["scaler"].transform(raw)
        fp  = int(_DP_FRAUD.predict(x)[0])
        fpr = round(float(_DP_FRAUD.predict_proba(x)[0][1])*100,2)
        rp  = int(_DP_RET.predict(x)[0])
        rpr = round(float(_DP_RET.predict_proba(x)[0][1])*100,2)
    except Exception as e:
        return jsonify({"ok":False,"error":str(e)}),400

    dec = "BLOCK" if fp else ("REVIEW" if rp else "APPROVE")
    return jsonify({
        "ok": True,
        "fraud": {"prediction":fp,"label":"FRAUDULENT" if fp else "LEGITIMATE","probability":fpr},
        "return_risk": {"prediction":rp,"label":"HIGH RISK" if rp else "LOW RISK","probability":rpr},
        "decision": dec,
        "decision_color": "#ef4444" if dec=="BLOCK" else ("#f59e0b" if dec=="REVIEW" else "#10b981"),
    })

# ── API: FL train (streaming via SSE-style JSON list) ─────────────────
@app.route("/api/fl/train", methods=["POST"])
@login_required
def api_fl_train():
    data, err = get_data()
    if err: return jsonify({"ok":False,"error":err}),400
    body    = request.get_json() or {}
    task    = body.get("task","fraud")
    nc      = int(body.get("n_clients",5))
    nr      = int(body.get("n_rounds",6))
    adp     = bool(body.get("add_local_dp",False))
    eps     = float(body.get("epsilon",1.0))
    round_logs, summary = federated_train(
        data, task=task, n_clients=nc, n_rounds=nr,
        add_local_dp=adp, epsilon=eps, secure_agg=True)
    inversion = model_inversion_risks()
    return jsonify({"ok":True,"rounds":round_logs,"summary":summary,"inversion":inversion})

# ── API: FL predict ───────────────────────────────────────────────────
@app.route("/api/fl/predict", methods=["POST"])
@login_required
def api_fl_predict():
    data, err = get_data()
    if err: return jsonify({"ok":False,"error":err}),400
    body = request.get_json() or {}
    task = body.get("task","fraud")
    try:
        raw = np.array([[float(body.get("amount",100)),
                         float(body.get("age",30)),
                         float(body.get("quantity",1)),
                         float(body.get("account_age",365)),
                         float(body.get("category_enc",0)),
                         float(body.get("payment_enc",0)),
                         float(body.get("device_enc",0)),
                         float(body.get("location_enc",0))]])
        nf = data["X_train"].shape[1]
        if raw.shape[1] < nf: raw = np.hstack([raw, np.zeros((1, nf-raw.shape[1]))])
        elif raw.shape[1] > nf: raw = raw[:,:nf]
        x = data["scaler"].transform(raw)
    except Exception as e:
        return jsonify({"ok":False,"error":str(e)}),400

    # If we have cloud global weights cached, use them for "global model" prediction.
    global _CLOUD_LAST_GLOBAL
    if _CLOUD_LAST_GLOBAL and _CLOUD_LAST_GLOBAL.get("weights") and (_CLOUD_LAST_GLOBAL.get("task") == task):
        w = _CLOUD_LAST_GLOBAL["weights"]
        coef = np.array(w["coef"], dtype=float).reshape(1, -1)
        intercept = np.array(w["intercept"], dtype=float).reshape(1)
        z = float(x @ coef.T + intercept)
        p = float(_sigmoid(np.array([z]))[0])
        prob = round(p * 100, 2)
        pred = int(p >= 0.5)
    else:
        from sklearn.linear_model import LogisticRegression
        y_tr = data[f"y_{task}_train"]
        clf  = LogisticRegression(max_iter=300, solver="lbfgs")
        clf.fit(data["X_train"], y_tr)
        pred = int(clf.predict(x)[0])
        prob = round(float(clf.predict_proba(x)[0][1])*100,2)
    label = ("FRAUDULENT" if pred else "LEGITIMATE") if task=="fraud" else ("HIGH RISK" if pred else "LOW RISK")
    dec   = "BLOCK" if pred and task=="fraud" else ("REVIEW" if pred else "APPROVE")
    col   = "#ef4444" if dec=="BLOCK" else ("#f59e0b" if dec=="REVIEW" else "#10b981")
    return jsonify({"ok":True,"task":task,"prediction":pred,"label":label,
                    "probability":prob,"decision":dec,"decision_color":col})


# ── API: Cloud FL (Colab+ngrok) ────────────────────────────────────────
@app.route("/api/fl/cloud/set_url", methods=["POST"])
@login_required
def api_fl_cloud_set_url():
    global _CLOUD_URL, _CLOUD_CLIENT_ID, _CLOUD_LAST_GLOBAL
    body = request.get_json() or {}
    url = (body.get("cloud_url") or "").strip().rstrip("/")
    if not url.startswith("http"):
        return jsonify({"ok": False, "error": "Invalid cloud URL. Paste your ngrok https URL (starts with https://)"}), 400
    _CLOUD_URL = url
    _CLOUD_CLIENT_ID = ""  # force re-register
    _CLOUD_LAST_GLOBAL = None
    return jsonify({"ok": True, "cloud_url": _CLOUD_URL})


@app.route("/api/fl/cloud/status", methods=["GET"])
@login_required
def api_fl_cloud_status():
    global _CLOUD_LAST_GLOBAL
    try:
        st, d = _cloud_get("/api/global")
        if st >= 400 or not d.get("ok"):
            return jsonify({"ok": False, "error": d.get("error") or "Cloud status error"}), 400
        _CLOUD_LAST_GLOBAL = d
        return jsonify({"ok": True, "cloud": d})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@app.route("/api/fl/cloud/push_update", methods=["POST"])
@login_required
def api_fl_cloud_push_update():
    global _CLOUD_LAST_GLOBAL
    data, err = get_data()
    if err:
        return jsonify({"ok": False, "error": err}), 400
    body = request.get_json() or {}
    task = (body.get("task") or "fraud").strip()
    n_epochs = int(body.get("local_epochs") or 1)
    use_dp = bool(body.get("add_local_dp") or False)
    eps = float(body.get("epsilon") or 1.0)
    max_samples = int(body.get("max_samples") or 25000)

    try:
        _ensure_cloud_client_id()
        t0 = time.time()
        coef, intercept, metrics, n_used = _local_train_one_step(
            data, task=task, n_epochs=n_epochs, max_samples=max_samples
        )
        if use_dp:
            coef, intercept = _maybe_add_local_dp_noise(coef, intercept, epsilon=eps)

        payload = {
            "client_id": _CLOUD_CLIENT_ID,
            "task": task,
            "n_samples": n_used,
            "coef": coef.ravel().tolist(),
            "intercept": intercept.ravel().tolist(),
            "metrics": metrics,
            "dp_applied": use_dp,
            "epsilon": eps if use_dp else None,
        }
        st, d = _cloud_post("/api/update", payload)
        if st >= 400 or not d.get("ok"):
            return jsonify({"ok": False, "error": d.get("error") or "Cloud update failed"}), 400
        _CLOUD_LAST_GLOBAL = (d.get("global") or {})
        return jsonify(
            {
                "ok": True,
                "client_metrics": {k: round(v * 100, 2) for k, v in metrics.items()},
                "train_ms": int((time.time() - t0) * 1000),
                "cloud_global": _CLOUD_LAST_GLOBAL,
            }
        )
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400

# ── Preload data on startup ───────────────────────────────────────────
with app.app_context():
    get_data()

if __name__ == "__main__":
    print("="*60)
    print("  PrivacyPulse — Privacy-Preserving ML")
    print("  Open: http://localhost:5000")
    print("  Login: analyst / privacy123  |  demo / demo1234")
    print("="*60)
    app.run(debug=True, port=5000)
