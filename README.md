<div align="center">

# ⚛️ PhysLaws

### *Discover Governing Physical Equations from Raw Video*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-Server-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Deep Learning](https://img.shields.io/badge/Deep%20Learning-Neural%20ODE-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)]()
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)]()

<br/>

> **Upload a video of a moving object — PhysLaws tracks it, learns the governing equation,  
> and explains the physics in plain terms. No labels. No prior knowledge. Just video.**

<br/>

---

</div>

## 🌟 What It Does

```
📹 Raw Video  →  🎯 Object Tracking  →  🧠 Neural Discovery  →  📐 Physical Equation
```

PhysLaws combines a **spatial-broadcast neural ODE** with **classical sparse regression** to:

| Step | What Happens |
|------|-------------|
| 🎥 **Perceive** | CNN encoders map each object frame to compact latent variables |
| ⚙️ **Dynamics** | Differentiable RK4 integrator learns `q̈ = Θ(q,q̇)ξ` from scratch |
| 🔬 **Symmetry** | Time-reversal, parity, rotation & Galilean tests eliminate forbidden terms |
| ✂️ **Sparsify** | Best-subset selection (≤ 3 terms) with parsimony penalty |
| 📏 **Calibrate** | Re-express in tracked coordinates → equation in physical units |
| ✅ **Verify** | Bootstrap CI, conservation laws, 30%-holdout forecast, identifiability |

---

## 🏆 Benchmark Results

> CPU · "Quick" effort · simulated videos with **known ground truth**

| System | Recovered Equation | Coefficient Error |
|:-------|:-------------------|:-----------------:|
| 🔵 Pendulum | `θ̈ = −9.80 sin θ` | **0.10 %** |
| 🔵 Pendulum 130° | `θ̈ = −9.78 sin θ` | 0.28 % |
| 🟢 Spring | `ẍ = −3.98 x` | 0.43 % |
| 🟡 Damped Spring | `ẍ = −3.997 x − 0.384 ẋ` | 2.1 % |
| 🟣 Orbit / Eccentric | `r̈ = −μ r/|r|³` (inverse-square) | **0.06 %** |
| 🔴 Two Bodies | mutual inverse-square, Newton's 3rd law | 3.1 % |

> All seven systems recover the **exact terms** of the true law. Pixel noise up to σ = 50/255 leaves the pendulum exact.

---

## 🚀 Quick Start

> You need **Python 3.10+** and ~2 GB free disk. No GPU required.

### Windows
```bat
1. Install Python from python.org  (tick "Add python.exe to PATH")
2. Unzip the project, open the folder
3. Double-click  run.bat
```
*First launch installs packages (3–6 min). Later starts take seconds. Browser opens at http://127.0.0.1:8000*

### macOS / Linux
```bash
cd physlaw_app
chmod +x run.sh && ./run.sh
```

### Manual (any system)
```bash
python -m venv .venv
# Windows:   .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate

pip install -r requirements.txt
python server.py
```

**Options:** `python server.py --port 8080 --threads 4 --no-browser`  
**Stop:** `Ctrl+C` in terminal

---

## 🌍 Online Deployment (Render, free)

The repo includes a `Dockerfile` and a `render.yaml` blueprint. On [Render](https://render.com): **New → Blueprint**, pick this repository, and click **Apply**.

Render's free tier (512 MB RAM, 0.1 CPU) is too small to train the network, so the online version runs in **showcase mode** (`PHYSLAW_SHOWCASE=1`): the built-in demos open instantly from results stored in `precomputed/`, and uploading your own video is disabled. To refresh those results after changing the method, run `python scripts/build_showcase.py` and commit `precomputed/`. On an instance with 2 GB+ RAM, set `PHYSLAW_SHOWCASE=0` to enable the full app.

| Environment variable | Effect |
|---|---|
| `PHYSLAW_SHOWCASE=1` | Serve precomputed demos only, disable uploads |
| `PHYSLAW_MAX_EFFORT` | Highest training effort allowed (`quick` / `standard` / `thorough`) |
| `PHYSLAW_MAX_UPLOAD_MB` | Reject larger uploads |
| `THREADS` | PyTorch CPU threads |

---

## 🖥️ Using the App

```
1. 📂  Drop a video or click "Analyse" on one of the 7 built-in demos
2. ⏳  Wait: ~2 min (Quick) / ~4 min (Standard) / ~9 min (Thorough) on CPU
3. 📊  Explore the results across six tabs
```

### Result Tabs at a Glance

| Tab | What You See |
|-----|-------------|
| 📐 **Equation** | Discovered law (typeset) found two independent ways + 95% bootstrap intervals |
| 🔭 **Physical Laws** | Named law, g/L, period, Hooke's ω, damping Q-factor, Kepler μ, mass ratio |
| 🔄 **Symmetry & Conservation** | 5 symmetry tests · energy, angular & linear momentum |
| 🎯 **Prediction** | 70/30 train-test split · pixel-level SSIM & PSNR |
| 📊 **Identifiability** | Mutual coherence · Donoho–Elad uniqueness · bootstrap term frequencies |
| 🧪 **Sandbox** | Change initial conditions → integrate the discovered law live |

**Download Report** → single self-contained HTML file with all figures embedded.

---

## 📹 Tips for Filming Your Own Video

```
✅  Fixed camera (tripod or phone leaning on something)
✅  Steady lighting, plain background
✅  One or two objects with clear colour/brightness contrast
✅  5–40 seconds · at least one full swing or orbit
✅  24–60 fps works fine
⚠️  For real units: measure a known length in scene, enter metres/pixel under Options
```

---

## 🗂️ Project Structure

```
physlaw_app/
│
├── 📄 server.py              # FastAPI server + job queue
│
├── 📦 physlaw/
│   ├── ingest.py             # video decoding, tracking, motion classification
│   ├── core.py               # neural model: encoders, decoder, sparse library, training
│   ├── analysis.py           # calibration, sparse regression, bootstrap, figures
│   ├── physics.py            # named laws, symmetry residuals, conservation
│   ├── symbolic.py           # equation typesetting + integrable symbolic law
│   ├── pipeline.py           # end-to-end job orchestration
│   └── report.py             # HTML report generator
│
├── 🌐 web/                   # Frontend (HTML + CSS + JS)
├── 🎬 demo_videos/           # 7 simulated demo videos
├── 📓 colab/                 # Google Colab notebook (pretrained model training)
├── 🧪 tests/                 # Unit tests
├── 📜 scripts/               # run_benchmarks.py · train_pretrained.py
├── 📊 benchmarks.json        # Measured benchmark results
└── 🚀 run.bat / run.sh       # One-click launchers
```

---

## 🔬 Method (One Page)

```
1. PERCEPTION   CNN encoder × object  →  latent (position + derivatives)
                Spatial soft-argmax keeps gradients flowing
2. DYNAMICS     q̈ = Θ(q, q̇) ξ   where Θ = {powers, sin/cos, 1/rⁿ, pairwise 1/rⁿ}
                Differentiable RK4 must reproduce the next frame
3. SYMMETRY     Ladder: time-reversal → parity → translation → rotation → Galilean
                Removes forbidden terms before fitting
4. SPARSITY     Exhaustive best-subset (≤ 3 terms) + parsimony penalty
5. CALIBRATION  Re-express latents in tracked coordinates → physical units
6. VERIFICATION Independent classical SINDy on tracked positions · bootstrap CIs
                Conservation laws · held-out forecast · identifiability bound
```

---

## ⚙️ Optional: Pretrained Models

No pretrained weights are shipped — every video trains from scratch (benchmarks above use this path).  
The `colab/` notebook trains models and writes `physlaw_bundle.zip`.

```
1. Run the Colab notebook → download physlaw_bundle.zip
2. Copy the .pt files into  models/
3. Restart the app
```
In **Automatic** mode the app tries each pretrained model first (only for videos matching demo parameters) and falls back to training otherwise.

---

## 🧪 Tests & Benchmarks

```bash
# Quick unit tests (~10 seconds)
python -m pytest -q

# Full benchmark regeneration (~30 minutes on CPU)
python scripts/run_benchmarks.py
```

---

## ⚠️ Honest Limits

| Limitation | Detail |
|-----------|--------|
| 📷 Fixed camera only | Moving cameras, occlusion and clutter degrade tracking |
| 📚 Fixed library | Polynomial · trigonometric · 1/rⁿ terms only — exotic forces get approximated |
| ⚖️ Scale-free | Masses as ratios only; lengths need a pixel-per-metre scale |
| 🔁 Short motions | Near-circular orbits / tiny swings make different laws look alike — Identifiability tab warns you |
| 🐢 CPU training | Network is small by design; "Thorough" gives cleaner results than "Quick" |

---

## 🛠️ Troubleshooting

| Symptom | Fix |
|---------|-----|
| *"No moving object found"* | Camera moved, or object blends into background |
| *Wrong number of objects* | Set 1 or 2 under Options |
| *Install fails on `torch`* | Install CPU build from pytorch.org, then `pip install -r requirements.txt` |
| *Page doesn't load* | Check terminal; try `python server.py --port 8080` |
| *Too slow* | Close other programs; set `--threads` = your CPU core count |

---

<div align="center">

*CSA4707 Deep Learning — Project: Discovering Interpretable Physical Laws from Raw Video*  
*Symmetry-Constrained Neural Discovery of Governing Equations for Multi-Object Dynamics*

<br/>

**[⭐ Star this repo](https://github.com/HemanthKumar9512/PhysLaws)** if you find it useful!

</div>
