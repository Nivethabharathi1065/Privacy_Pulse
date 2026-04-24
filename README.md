<<<<<<< HEAD
# PrivacyPulse — Privacy-Preserving ML Platform
## CAT II Project — Differential Privacy + Federated Learning

### Quick Start
```bash
pip install flask scikit-learn pandas numpy diffprivlib
python app.py
# Open http://localhost:5000
```

### Login Credentials
| Username | Password    | Role    |
|----------|-------------|---------|
| analyst  | privacy123  | Analyst |
| demo     | demo1234    | Viewer  |
| admin    | pulse@2025  | Admin   |

### Dataset
Place your Kaggle CSV here:
  data/Fraudulent_E-Commerce_Transaction_Data.csv

The file in data/ is a 5000-row sample for testing.
Replace with the full 1.47M row Kaggle dataset for production.

### Dashboard 1 — Differential Privacy
- Auto-loads dataset on login
- Epsilon slider (0.1 → 10) + Gaussian/Laplace/Exponential noise
- Live training terminal log
- Real vs Noisy gradient bar visualisation
- Gradient noise table (8 features)
- 4 charts: Epsilon sweep, Feature noise, Radar, Noise histogram
- Model inversion attack comparison
- Dual prediction: Fraud + Return Risk

### Dashboard 2 — Federated Learning
- 5 regional clients (North/South/East/West/Central)
- 1 central server (FedAvg aggregation)
- Live client animation with status per round
- Sent = Received symmetry proof chart
- Per-client accuracy across rounds chart
- FL vs Centralised comparison (4 metrics)
- Model inversion risk: Centralised (74%) vs FL (9%) vs FL+DP (2%)
- Dual prediction: choose Fraud or Return Risk

### Cloud Federated Learning (Colab + ngrok) — Real Client → Cloud
This project now supports a simple “global model in the cloud” flow:
- **Local (your PC)**: trains one lightweight local step and uploads only **weights + local metrics**
- **Cloud (Colab)**: aggregates updates with **FedAvg** and exposes **global stats + global weights**
- Your local dashboard can **pull the global stats** and use the **global weights for prediction**

#### Step 1 — Start the cloud server in Colab
1. Open a new Colab notebook.
2. Run:

```bash
!pip -q install flask numpy pyngrok
```

3. Upload `PrivacyPulse/cloud_colab_server.py` into Colab (or copy-paste its content into a cell and save it as `cloud_colab_server.py`).
4. Start the server + ngrok tunnel:

```python
from pyngrok import ngrok
import threading, os

# If ngrok asks, set your auth token once:
# ngrok.set_auth_token("YOUR_NGROK_AUTHTOKEN")

public_url = ngrok.connect(5001, "http")
print("NGROK URL:", public_url)

def run():
    os.system("python cloud_colab_server.py")

threading.Thread(target=run, daemon=True).start()
```

Keep the Colab runtime running. Copy the printed **NGROK URL** (it looks like `https://xxxx.ngrok-free.app`).

#### Step 2 — Run your local app
```bash
pip install -r requirements.txt
python app.py
```

#### Step 3 — Connect and push updates from your FL dashboard
1. Login → open **Federated Learning** dashboard.
2. In **Cloud Aggregator (Colab + ngrok)**:
   - Paste the ngrok URL
   - Click **Connect**
   - Click **Push Local Update** (repeat a few times to see global stats improve)
3. The dashboard terminal will log:
   - Your **client metrics**
   - The **cloud global metrics** after aggregation

Notes:
- This is a demo FedAvg aggregator (no auth). For real deployments, add auth + TLS validation.
- The “Local DP on Weights” toggle adds simple Laplace noise before upload.

### File Structure
```
PrivacyPulse/
├── app.py                    Flask app + all API routes
├── cloud_colab_server.py      Cloud aggregator (run in Colab behind ngrok)
├── requirements.txt
├── data/                     Put Kaggle CSV here
├── utils/
│   ├── preprocess.py         Data loading + feature engineering
│   ├── dp_trainer.py         Custom DP-LR + epsilon sweep
│   └── fl_trainer.py         FedAvg simulation (5 clients)
├── templates/
│   ├── base.html             Navbar + 3D canvas
│   ├── login.html            Secure login page
│   ├── index.html            Home
│   ├── dp_dashboard.html     Dashboard 1
│   └── fl_dashboard.html     Dashboard 2
└── static/
    ├── css/style.css
    └── js/
        ├── bg3d.js           3D particle network background
        ├── dp.js             DP dashboard logic
        └── fl.js             FL dashboard logic
```
=======
# Privacy_Pulse
Privacy Pulse is a secure ML system for fraud detection using Differential Privacy and Federated Learning on a 1.47M e-commerce dataset. It applies Gaussian, Laplace, and Exponential noise with ε (0.1–10) and trains across 5 regional clients using FedAvg without sharing raw data, ensuring privacy and reducing leakage risk.
>>>>>>> 7b14892fcac428336c7baf3d700999b6becfae78
