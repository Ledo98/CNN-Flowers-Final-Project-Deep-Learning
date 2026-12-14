# 🌸 Flowers CNN — From Scratch vs Fine-tuned MobileNetV2

Deep Learning course project (Lecture 8 — *"Creating CNN Deep Learning Models
with Python"*). We train a CNN **from scratch**, diagnose its overfitting, fix
it with the **full regularization toolbox from the lecture slides**, then
fine-tune **MobileNetV2** and compare everything on the 5-class
*flower_photos* dataset (3,670 images: daisy, dandelion, roses, sunflowers,
tulips).

| Model | Test accuracy* | Overfitting | Lecture 8 tools |
|---|---|---|---|
| Model 1 — CNN from scratch (bare) | 68.2% | severe (on purpose) | architecture only |
| Model 1b — scratch + regularization | ≈ 79% | controlled | augmentation + **BatchNorm** + **Dropout(0.5)** + **L2** + **ReduceLROnPlateau** |
| Model 2 — MobileNetV2 (fine-tuned) | **91.8%** | controlled | transfer learning (2-phase) |

\* numbers from the saved training run; Model 1b's column changes after
re-running §3.5 (BatchNorm + L2 were added in v2).

## Repository structure

```
├── CNN_Project_Flowers_v2.ipynb   # full training pipeline (Colab-ready)
├── app.py                         # Streamlit demo app
├── requirements.txt               # dependencies for the demo app
├── models/                        # (created by §6) put the saved .keras files here
│   ├── flowers_mobilenetv2_finetuned.keras
│   └── flowers_cnn_from_scratch.keras
└── README.md
```

## 1) Train the notebook in Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-USERNAME/flowers-cnn-project/blob/main/CNN_Project_Flowers_v2.ipynb)
*(replace `YOUR-USERNAME` after the first push — see §2)*

1. Open the notebook in Colab (upload it, or click the badge once the repo is on GitHub).
2. `Runtime → Change runtime type → T4 GPU`.
3. `Runtime → Run all` — the scratch models train in ~10–15 min on GPU, the
   fine-tuning phase ~10 min more.
4. §6 saves the two `.keras` model files — download them from the Colab file
   browser and commit them to `models/` so the Streamlit app can use them.

## 2) Put the notebook on GitHub (two ways)

**From Colab (easiest):** `File → Save a copy in GitHub` → authorize your
GitHub account → pick the repository and branch → Colab commits the notebook
for you. Any later save with the same option updates that file.

**From your computer (git):**
```bash
git clone https://github.com/YOUR-USERNAME/flowers-cnn-project.git
cd flowers-cnn-project
# copy the notebook / model files here, then:
git add .
git commit -m "CNN Flowers project: BN + L2 + LR scheduling + feature maps"
git push origin main
```

## 3) Run the Streamlit app

### a) Locally
```bash
pip install -r requirements.txt
streamlit run app.py        # → http://localhost:8501
```

### b) Live demo from inside Google Colab (tunnel)
```python
# cell 1 — start the app in the background
!pip -q install streamlit
get_ipython().system_raw("streamlit run app.py --server.port 8501 &")

# cell 2 — create a public tunnel (no account needed)
!npm install -g localtunnel
!curl ipv4.icanhazip.com   # this IP is the "tunnel password" the page asks for
!lt --port 8501            # prints your public URL
```
Open the printed URL, type the IP from the `curl` command as the tunnel
password, and the app runs live from Colab. (Alternative: `pyngrok` with a
free token from dashboard.ngrok.com.)

### c) Public link via Streamlit Community Cloud (recommended for submission)
1. Push this repo (with `app.py`, `requirements.txt` **and the two `.keras`
   model files**) to GitHub.
2. Go to <https://share.streamlit.io> → sign in **with GitHub**.
3. `New app →` pick your repo, branch `main`, main file `app.py` → `Deploy`.
4. You get a permanent public URL like
   `https://YOUR-USERNAME-flowers-cnn-app.streamlit.app`.

> The model files must be inside the repository for the Cloud build to find
> them (they are ~15–45 MB each, well under GitHub's 100 MB limit).

## Lecture 8 coverage map

| Lecture slide | Where in the project |
|---|---|
| 7 steps: load → build → compile → train → evaluate → predict | notebook §2–§6 |
| *Implementing Data Augmentation* | §2.4 (identical code) |
| *Implementing Dropout* | §3.5 — `Dropout(0.5)` |
| *Implementing Batch Normalization* | §3.5 — BN before activation |
| *Handling Overfitting (aug/dropout/L1L2/early stopping)* | §3.4–§3.5 |
| *Learning Rate Scheduling* | §3.5 — `ReduceLROnPlateau` |
| *Visualizing CNN Layers* | §3.3b — feature maps |
| *Transfer Learning* | §4 — MobileNetV2 2-phase fine-tuning |
| Confusion matrix lecture | §5.1 — CM + precision/recall/F1 report |
