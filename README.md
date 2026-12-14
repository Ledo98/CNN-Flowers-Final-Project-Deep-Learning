# 🌸 Flowers CNN — From Scratch vs Fine-tuned MobileNetV2

**Author:** Mohamed Waleed Mohamed Radwan

**🔴 Live demo (Streamlit):**
<https://ledo98-cnn-flowers-final-project-deep-learning-app-filthe.streamlit.app/>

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
├── CNN_Project_Flowers_v2.ipynb          # full training pipeline (Colab-ready, results included)
├── app.py                                # Streamlit demo app — shows only the models it finds
├── requirements.txt                      # dependencies for the demo app
├── .gitignore
├── flowers_mobilenetv2_finetuned.keras   # Model 2 (~10 MB) — powers the live demo
└── README.md
```

> The scratch CNN model (`flowers_cnn_from_scratch.keras`, ~45 MB) exceeds
> GitHub's 25 MB web-upload limit — see §2 below for the GitHub Releases
> route, then wire it in with `RELEASE_URLS` in `app.py`.

## 1) Train the notebook in Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1JHh7U1zXFZm34eBevB-BSS6SNJd8A4ZM?usp=sharing)

1. Open the notebook with the badge above (or upload it to Colab).
2. `Runtime → Change runtime type → T4 GPU`.
3. `Runtime → Run all` — the scratch models train in ~10–15 min on GPU, the
   fine-tuning phase ~10 min more.
4. §6 saves the `.keras` model files — download them from the Colab file
   browser: the MobileNetV2 model goes straight into the repo; the big
   scratch model goes through a GitHub Release (§2).

## 2) Updating the repo on GitHub (two ways)

**From Colab (easiest):** `File → Save a copy in GitHub` → pick this
repository and branch `main` → Colab commits the notebook for you.

**From the GitHub website:** `Add file → Upload files` → drag the files →
`Commit changes`. (Web uploads are limited to **25 MB per file**.)

**From your computer (git — files up to 100 MB):**
```bash
git clone https://github.com/Ledo98/CNN-Flowers-Final-Project-Deep-Learning.git
cd CNN-Flowers-Final-Project-Deep-Learning
# copy the notebook / model files here, then:
git add .
git commit -m "CNN Flowers project: BN + L2 + LR scheduling + feature maps"
git push origin main
```

### If GitHub refuses a file over 25 MB

`flowers_mobilenetv2_finetuned.keras` (~10 MB) uploads fine; the scratch
model (~45 MB) does not. Two fixes:

**Option A — GitHub Releases (web only, no git needed):**
1. On the repo page → **Releases** (right column) → **Create a new release**.
2. Tag: type `v1` → *Create new tag `v1` on publish* · Title: `Trained models`.
3. Drag `flowers_cnn_from_scratch.keras` into *Attach binaries…* → **Publish release**.
4. Click the uploaded asset and copy its URL — it looks like
   `https://github.com/Ledo98/CNN-Flowers-Final-Project-Deep-Learning/releases/download/v1/flowers_cnn_from_scratch.keras`
5. In `app.py`, uncomment the two `RELEASE_URLS` lines and paste the URL →
   commit. The app downloads the file automatically on first run and both
   models appear in its sidebar.

**Option B — git push:** the command line accepts files up to 100 MB
(`git add` the `.keras` file and push — commands above).

## 3) Run the Streamlit app

### a) Live demo (already deployed) 🔴

<https://ledo98-cnn-flowers-final-project-deep-learning-app-filthe.streamlit.app/>

Deployed on Streamlit Community Cloud directly from this repository — every
commit to `main` redeploys it automatically.

### b) Locally
```bash
pip install -r requirements.txt
streamlit run app.py        # → http://localhost:8501
```
`app.py` looks for the models next to itself or inside `./models/`, and shows
in its sidebar only the models it actually finds. Files over the 25 MB
web-upload limit go through a GitHub Release + `RELEASE_URLS` (§2 above).

### c) Live demo from inside Google Colab (tunnel)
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
