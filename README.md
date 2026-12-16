# Physical Laws from Video

Upload a video of a moving object. The program tracks it, learns the variables that describe the motion,
and writes the governing equation. It then checks that equation against symmetry, conservation and
prediction tests and explains the physics in plain terms.

*CSA4707 Deep Learning. Project: Discovering Interpretable Physical Laws from Raw Video, Symmetry-Constrained Neural Discovery of Governing Equations for Multi-Object Dynamics.*

---

## 1. Install and run (about 5 minutes)

You need **Python 3.10 or newer** and about 2 GB of free disk space. A GPU is not required.

### Windows
1. Install Python from python.org (tick "Add python.exe to PATH").
2. Unzip the project, open the folder, double-click **run.bat**.
   The first start creates a private environment and installs the packages (3 to 6 minutes). Later starts take seconds.
3. Your browser opens at http://127.0.0.1:8000. If it does not, open that address yourself.

### macOS / Linux
```bash
cd physlaw_app
chmod +x run.sh
./run.sh
```

### Manual install (any system)
```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
python server.py
```
Options: `python server.py --port 8080 --threads 4 --no-browser`

Stop the program with Ctrl+C in the terminal.

## 2. Using the app

1. **New analysis.** Drop a video onto the page, or press "Analyse this video" under one of the seven built-in demos.
2. Wait. Training on your video takes about 2 minutes (Quick), 4 minutes (Standard) or 9 minutes (Thorough) on a normal laptop CPU. A progress bar shows each stage.
3. Read the result page:
   * **Equation** — the discovered law, typeset, found two independent ways (neural network on the pixels, and classical sparse regression on tracked positions) with 95% bootstrap intervals.
   * **Physical laws** — the named law and its numbers: pendulum g/L, period and amplitude correction; Hooke's law and ω; damping rate and quality factor; inverse-square strength μ and Kepler period; Newton's third law and the mass ratio of two bodies.
   * **Symmetry and conservation** — time reversal, mirror, translation, rotation and Galilean-boost tests; energy, angular momentum and momentum along the observed and the predicted motion.
   * **Prediction** — the law is fitted on the first 70% of the video and must predict the remaining 30% from one starting state; compared with constant-velocity and polynomial baselines. Pixel-level video prediction (SSIM, PSNR) is reported too.
   * **Identifiability** — mutual coherence and the Donoho–Elad uniqueness bound, bootstrap term-selection frequencies, how well the learned latent variables match tracked motion.
   * **Sandbox** — change the starting position and velocity and integrate the discovered law (extrapolation to motion not in the video).
   * **Details** — how the video was processed, tracking overlay, raw terms.
4. **Download report** saves the whole analysis as one HTML file with the figures embedded.
5. **History** lists earlier analyses. **Benchmarks** shows measured results on simulated videos with known ground truth.

### Filming your own video
* Fixed camera (tripod or a phone leaning on something), steady lighting, plain background.
* One or two objects with a clear colour or brightness difference from the background. Nothing else should move.
* 5 to 40 seconds, at least one full swing or orbit. 24 to 60 fps is fine.
* Pendulum: keep the pivot inside the frame (or at least the arc).
* To get real units, measure something in the scene, divide by its length in pixels in the *original* video, and enter metres per pixel under Options. Without it, only scale-free quantities (g/L, ω, damping, mass ratio) are meaningful.

## 3. What is inside

```
server.py             web server (FastAPI) + job queue
physlaw/ingest.py     video decoding, object tracking, motion classification
physlaw/core.py       neural model: object encoders, spatial-broadcast decoder, differentiable
                      latent dynamics with a sparse symbolic library, training, evaluation
physlaw/analysis.py   calibration to physical units, structure selection (symmetry ladder, force centre),
                      classical sparse regression + bootstrap, rollouts, figures
physlaw/physics.py    named laws, symmetry residual tests, conservation analysis
physlaw/symbolic.py   typeset equations and the integrable symbolic law
physlaw/pipeline.py   the end-to-end job
physlaw/report.py     HTML report
web/                  front end
scripts/              run_benchmarks.py (regenerates benchmarks.json), train_pretrained.py
demo_videos/          seven simulated demo videos
tests/                quick tests: python -m pytest -q
```

### Method in one page
1. **Perception.** One encoder per object (CNN + spatial soft-argmax) maps a 32×32 object image to a few latent numbers; a decoder redraws the frame.
2. **Dynamics.** The latent obeys q̈ = Θ(q, q̇)ξ, with Θ a library of candidate terms (powers, sin/cos, central 1/rⁿ and pairwise 1/rⁿ forces) and ξ sparse. A differentiable Runge–Kutta integrator must reproduce the next frames.
3. **Symmetry.** Time reversal, parity, translation, rotation and Galilean invariance remove forbidden terms. For an unlabelled video the program chooses the most restrictive hypothesis that explains the tracked motion within a tolerance (a "symmetry ladder").
4. **Sparsity.** Exhaustive best-subset selection (at most three terms per equation) with a parsimony penalty.
5. **Calibration.** A latent variable has arbitrary scale and offset, so the learned field is re-expressed in tracked coordinates (tracking is never used for training), which gives an equation in physical units.
6. **Verification.** Independent classical regression on tracked positions with block-bootstrap intervals; symmetry residuals; conservation laws; held-out forecast; identifiability bound.

### Optional: pretrained models
No pretrained models are shipped; every video is analysed by training on it (the benchmarks above use this path). `colab/` holds the Colab notebook; it writes `physlaw_bundle.zip`. Put the `.pt` files from its `models/` folder into this project's `models/` folder, then restart the app. In Automatic mode the app tries each pretrained model first (only for videos with a 0.1 s frame step shot like the built-in demos) and falls back to training on the uploaded video.

## 4. Measured results (Benchmarks tab, `benchmarks.json`)

Simulated videos with known ground truth, CPU, "Quick" effort:

| System | Recovered equation | Coefficient error |
|---|---|---|
| Pendulum | θ̈ = −9.80 sin θ | 0.10% |
| Pendulum, 130° swing | θ̈ = −9.78 sin θ | 0.28% |
| Spring | ẍ = −3.98 x | 0.43% |
| Damped spring | ẍ = −3.997 x − 0.384 ẋ | 2.1% |
| Orbit / eccentric orbit | inverse-square, r̈ = −μ r/|r|³ | 0.06% |
| Two bodies | mutual inverse-square, opposite signs (Newton's third law) | 3.1% |

* All seven recover the exact terms of the true law; the pendulum stays exact with pixel noise up to σ = 50/255.
* A phone-style clip (640×480, 25 fps, cluttered background, in `sample_uploads/`) gives g/L = 8.18 against a true 8.175.
* Extrapolation: trained on a near-circular orbit, the law predicts an eccentric orbit with 0.0006 relative error, a black-box network 2.4. Trained on a small pendulum swing the law cannot tell sin θ from θ (−9.6 θ) and fails on a large swing, like the black box; the Identifiability tab warns about exactly this.
* On held-out frames of the same video a black-box network on tracked positions is often as accurate as the law (pendulum 0.0020 vs 0.0016) or better. The law's gain is the interpretable equation and extrapolation to new states.
* The network read directly from pixels sometimes gives rougher coefficients than the tracking-based fit (for example on the 130° swing); the headline equation is therefore the tracking-based, bootstrap-checked one and both are shown.

## 5. Honest limits

* Designed for a fixed camera and one or two visible bodies. Clutter, moving cameras, large perspective changes and occlusion degrade tracking, and the equation can be no better than the tracked positions.
* The library covers polynomial, trigonometric and 1/rⁿ central or pairwise terms. A force outside that family is approximated by the closest terms, and the Prediction tab shows how well that works.
* Masses are identifiable only as ratios; lengths need a scale; the pendulum angle is measured from the downward image vertical.
* Short or nearly circular motions make different laws look alike. The Identifiability tab says when that happens.
* Training runs on CPU, so the network is small. Results from "Quick" can be rougher than "Thorough"; the classical cross-check does not depend on the network.

## 6. Troubleshooting
* *"No moving object found"* — the camera moved, or the object is too similar to the background.
* *Wrong number of objects* — pick 1 or 2 under Options.
* *Install fails on `torch`* — install the CPU build from pytorch.org following their selector, then `pip install -r requirements.txt` again.
* *Page does not load* — check the terminal for errors; try `python server.py --port 8080`.
* *Slow* — close other programs; use `--threads` equal to your CPU cores.

## 7. Tests and benchmarks
```bash
python -m pytest -q                       # about 10 seconds
python scripts/run_benchmarks.py          # regenerates benchmarks.json (about 30 minutes on CPU)
```
#   P h y s L a w s  
 