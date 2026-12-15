# KalSea-v2 (`4D-SCMOGP`)

**4D-Var Spectral-Channel Multi-Output Gaussian Process Caching for Training-Free FLUX.1-dev Acceleration**

KalSea-v2 is a self-contained, training-free drop-in acceleration framework for 50-step **FLUX.1-dev** (`1024×1024`, `bf16`, `guidance=3.5`), available in two modes:
- **`KalSea-v2 Online` (`FR-MGP`, Recommended — `0 MB` zero-calibration)**: 100% online analytical method—no precomputed files, just set `nfe=13 / 18 / 20 / 21` (or any integer NFE). Achieves **`+2.60 dB`** at 13 NFE (`25.13 dB`, 80.5% win), **`+2.06 dB`** at 18 NFE (**`29.75 dB`**, surpassing even the 16-MB calibrated model and exceeding KalSea v0.2's 20.84-NFE PSNR with 2.84 fewer NFE!), and **`+1.97 dB`** at 21 NFE (**`31.64 dB`**, **-29.2% LPIPS**).
- **`KalSea-v2 Calibrated` (`4D-SCMOGP`, optional `16 MB` bundle)**: Empirical-Bayes cross-channel GP calibrated on 16 disjoint prompts; reaches **`25.40 dB` (`+2.87 dB`)** at 13 NFE and **`30.97 dB` (`+1.29 dB`)** at 20 NFE.

For the full publication-formatted research paper (with Pareto frontiers, physics autopsy plots, statistical distributions, qualitative comparisons, zero-calibration online derivations, and LaTeX source), see **[`paper/KalSea_v2_Tech_Report.pdf`](paper/KalSea_v2_Tech_Report.pdf)** (or the Markdown summary in [`TECH_REPORT.md`](TECH_REPORT.md)).

---

## Headline Results on Held-Out DrawBench-200 (200 Prompts)

All evaluations follow the exact official KalSea FLUX.1-dev protocol (50 Euler steps, `1024×1024`, `guidance=3.5`, `bf16`, seed = prompt index `0..199`, scored against bit-exact uncached 50-step references using 8-bit RGB PSNR, `7×7` SSIM, and AlexNet LPIPS on a single NVIDIA B200). Calibration used strictly **16 disjoint prompts** (`calib/prompts_calib16.txt`) with zero DrawBench-200 access.

| Regime | Method | Calib | NFE | Lat. (s) | Speedup | PSNR ↑ | Δ PSNR vs v0.2 (95% CI) | Win % | Worst-10 ↑ | SSIM ↑ | LPIPS ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **13 NFE** | KalSea v0.2 ($\delta=0.6$) | 0 MB | 13.00 | 1.513 | 3.38× | 22.53 | — | — | 13.54 | 0.8414 | 0.1538 |
| | **KalSea-v2 Online (`FR-MGP`, exact `sea13`)** | **0 MB** | **13.00** | **1.432** | **3.57×** | **22.68** | **+0.15** `[-0.02, +0.33]` | 58.5% | 13.50 | **0.8429** | **0.1530** |
| | **KalSea-v2 Calib (exact `sea13`)** | 16 MB | **13.00** | **1.395** | **3.67×** | **22.77** | **+0.24** `[+0.10, +0.40]` | 63.5% | 13.51 | **0.8452** | **0.1523** |
| | **KalSea-v2 Online (`FR-MGP`, `nfe=13`)** | **0 MB** | **13.00** | **1.428** | **3.58×** | **25.13** | **+2.60** `[+2.11, +3.10]` | **80.5%** | **15.92** | **0.8649** | **0.1260** |
| | **KalSea-v2 Calib (`4D-SCMOGP`, `nfe=13`)** | 16 MB | **13.00** | **1.391** | **3.68×** | **25.40** | **+2.87** `[+2.37, +3.39]` | **77.5%** | **16.43** | **0.8704** | **0.1248** |
| **18 NFE** | KalSea v0.2 ($\delta=0.37$) | 0 MB | 18.14 | 2.030 | 2.52× | 27.69 | — | — | 16.85 | 0.9157 | 0.0706 |
| | **KalSea-v2 Calib (`4D-SCMOGP`, `nfe=18`)** | 16 MB | **18.00** | **1.901** | **2.69×** | 29.61 | **+1.92** `[+1.50, +2.35]` | **75.0%** | **19.45** | 0.9324 | 0.0558 |
| | **KalSea-v2 Online (`FR-MGP`, `nfe=18`)** | **0 MB** | **18.00** | **1.936** | **2.64×** | **29.75** | **+2.06** `[+1.63, +2.49]` | **74.5%** | **19.40** | **0.9330** | **0.0554** |
| **20–21 NFE** | KalSea v0.2 ($\delta=0.3$) | 0 MB | 20.84 | 2.31* | 2.21× | 29.67 | — | — | 17.88 | 0.9357 | 0.0524 |
| | **KalSea-v2 Online (`FR-MGP`, `nfe=20`)** | **0 MB** | **20.00** | **2.143** | **2.39×** | 30.78 | **+1.10** `[+0.68, +1.53]` | 60.5% | 20.19 | 0.9444 | 0.0451 |
| | **KalSea-v2 Calib (`4D-SCMOGP`, `nfe=20`)** | 16 MB | **20.00** | **2.103** | **2.43×** | 30.97 | **+1.29** `[+0.88, +1.71]` | 64.0% | 20.47 | 0.9464 | 0.0422 |
| | **KalSea-v2 Calib (`4D-SCMOGP`, `nfe=21`)** | 16 MB | 21.00 | **2.203** | **2.32×** | 31.35 | **+1.68** `[+1.26, +2.10]` | 70.0% | 20.54 | 0.9501 | 0.0394 |
| | **KalSea-v2 Online (`FR-MGP`, `nfe=21`)** | **0 MB** | 21.00 | **2.240** | **2.28×** | **31.64** | **+1.97** `[+1.52, +2.42]` | **71.5%** | **20.66** | **0.9514** | **0.0371** |

- **Zero-calibration Pareto breakthrough**: **`KalSea-v2 Online` (`0 MB` calibration)** at **18.00 NFE** (`29.75 dB`, `1.936s`) **exceeds** KalSea v0.2 at **20.84 NFE** (`29.67 dB`, `2.31s`) using **2.84 fewer NFE** and **~374 ms less latency**, and at **21.00 NFE** reaches **`31.64 dB`** (`0.9514` SSIM, **`0.0371` LPIPS = -29.2% perceptual error**)—even surpassing our 16-MB calibrated model at 18 and 21 NFE because live per-prompt $x_0$-deflation and RMS amplitude envelopes eliminate finite-sample calibration mismatch!
- **Statistical significance**: All four full KalSea-v2 operating points beat KalSea v0.2 with paired Wilcoxon $p \le 1.95 \times 10^{-8}$ (down to $p = 7.03 \times 10^{-21}$ at 13 NFE) and peak VRAM `33.88–33.89 GiB`.
- \* Clean single-GPU B200 latency from KalSea's paper (`2.31s–2.35s`) and clean re-timing (`2.316s` on Dev-24); the archived `fidelity_0.3.json` logged `3.349s` under GPU contention, so we report the fair uncontended `2.31s` reference here.

---

## Core Innovations (`4D-SCMOGP`)

1. **64-D Velocity-Space Caching**: Predicts and smooths directly in the packed 64-D velocity output space rather than 3072-D residual space, completely bypassing `x_embedder`, `context_embedder`, `pos_embed`, `block0.norm1`, `norm_out`, and `proj_out` on cached steps (`-6%` to `-10%` wall-clock latency at identical NFE).
2. **Unpacked `128×128` 10-Band 2D-DCT + Empirical-Bayes 16×16 Cross-Channel Multi-Output GP with $x_0$ Co-Kriging (`SC-MOGP10`)**: Inverts FLUX's exact `2×2` spatial packing (`[4096, 64] ↔ [16, 128, 128]`), decomposes into 10 radial frequency bands, models full `16×16` cross-channel temporal covariance jointly with the known initial noise $x_0$, and applies finite-sample Empirical-Bayes shrinkage.
3. **Decoupled Low-Drift Causal Predictor**: Blends `50%` Markov-3 `SC-MOGP10` (last 3 anchors + $x_0$) with `50%` exponentially damped linear step-trend ($\tau = 0.3$) to control Lebesgue-constant extrapolation amplification and keep closing anchors on-manifold.
4. **Weak-Constraint 4D-Var Heteroscedastic Drift-Noise Smoothing (`WC-4DVar-R`)**: Injects precomputed physical drift-noise variance $R_b = \alpha_{R,\text{mid}} J_{\text{norm}}(b,\text{band})^2 \text{Var}(\Delta x_b)$ onto closing anchors $b < 49$ inside the GP Gram matrix so the smoother avoids overfitting drifted mid-trajectory evaluations while preserving clean step-49 observations ($\alpha_{R,49}=0$).
5. **On-Manifold Band-Wiener Step-49 Continuation (`Cont49`) + Exact `bf16` PCGS**: Corrects the steep step-49 velocity Jacobian cliff ($\sigma_{49} = 0.0606$) via a 7-band DCT Wiener Jacobian operator before exact `bf16`-matched PCGS step division.
6. **Zero-Leakage Constrained-Bellman Tail-Physics Schedules**: Places dense early anchors during the high-sensitivity structural formation window (`223×` higher RGB-MSE sensitivity than late gaps) plus a tight pre-step-49 anchor to bound final Jacobian drift.

All schedule-dependent GP/4D-Var weight matrices are precomputed once on CPU `float64` at initialization; inference executes pure GPU tensor ops at **<0.3 ms/step** with a **16.09 MB** calibration table (`calib/kalsea_v2_calib_flux.pt`).

---

## Quickstart

### Installation

```bash
git clone https://github.com/shreeyut1905/KalSea-v2.git
cd KalSea-v2
pip install -r requirements.txt
```

### Drop-in Python API

#### Option A: 100% Online Zero-Calibration Mode (`0 MB`, Recommended — Just Set `nfe`)

```python
import torch
from diffusers import DiffusionPipeline
from kalsea_v2 import KalSeaV2OnlineCache

pipe = DiffusionPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-dev", torch_dtype=torch.bfloat16
).to("cuda")

# Zero precomputed files! Works for ANY integer nfe (e.g. 13, 18, 20, 21)
cache = KalSeaV2OnlineCache(nfe=18).attach(pipe)

gen = torch.Generator(device="cuda").manual_seed(0)
image = pipe(
    prompt="A red colored car.",
    num_inference_steps=50,
    height=1024,
    width=1024,
    guidance_scale=3.5,
    max_sequence_length=512,
    generator=gen,
).images[0]
image.save("out_online.png")
cache.detach()
```

#### Option B: Precomputed 16-MB Calibration Mode (`4D-SCMOGP`)

```python
from kalsea_v2 import KalSeaV2Engine, KalSeaV2Cache

engine = KalSeaV2Engine()                           # loads calib/kalsea_v2_calib_flux.pt (16 MB)
cache = KalSeaV2Cache(engine, nfe=13).attach(pipe)  # presets: 13, 18, 20, 21, "sea13"
```

### CLI Generation

```bash
# 100% online zero-calibration mode at 18 NFE (29.75 dB mean PSNR on DrawBench-200, 0 MB calib)
python scripts/generate_flux.py --online --prompt "A red colored car." --nfe 18 --seed 0 --out_dir outputs/demo_online

# Calibrated 4D-SCMOGP mode at 13 NFE (3.68x speedup, 25.40 dB mean PSNR on DrawBench-200)
python scripts/generate_flux.py --prompts_file calib/prompts_dev24.txt --nfe 13 --out_dir outputs/dev24_13
```

### Re-Calibrating From Scratch (~2.5 min on 1 GPU)

A precomputed zero-leakage calibration table is bundled at `calib/kalsea_v2_calib_flux.pt`. To regenerate it from the 16 disjoint calibration prompts:

```bash
python calib/calibrate_flux.py \
    --prompts calib/prompts_calib16.txt \
    --out calib/kalsea_v2_calib_flux.pt
```

### Reproducing DrawBench-200 Evaluation

```bash
# Generate uncached 50-step references + all KalSea-v2 presets
python scripts/eval_drawbench200.py --generate --gen_ref \
    --prompts /path/to/DrawBench200.txt \
    --out_root ./drawbench200_runs \
    --presets 13 18 20 21 sea13

# Score PSNR / 7x7 SSIM / AlexNet LPIPS (+ optional paired bootstrap CIs vs baseline JSON)
python scripts/eval_drawbench200.py --score \
    --ref_dir ./drawbench200_runs/ref \
    --out_root ./drawbench200_runs \
    --presets 13 18 20 21 sea13
```

---

## Repository Structure

```text
KalSea-v2/
├── README.md                          # Overview, headline DrawBench-200 results, quickstart
├── TECH_REPORT.md                     # Markdown technical summary
├── paper/
│   ├── KalSea_v2_Tech_Report.pdf      # Compiled 13-page research paper PDF (figures, tables, proofs)
│   ├── kalsea_v2_paper.tex            # LaTeX paper source
│   ├── refs.bib                       # Verified BibTeX bibliography
│   ├── make_figures.py                # Reproducible matplotlib figure generator
│   └── figures/                       # Vector PDF figures & qualitative DrawBench-200 comparison
├── requirements.txt
├── kalsea_v2/
│   ├── __init__.py
│   ├── spectral.py                    # Orthonormal 2D-DCT, 64x64/128x128 radial bands, exact FLUX unpack/pack
│   ├── cache.py                       # KalSeaV2Engine & KalSeaV2Cache (16 MB calibrated 4D-SCMOGP)
│   └── online.py                      # KalSeaV2OnlineCache (0 MB zero-calibration FR-MGP)
├── calib/
│   ├── calibrate_flux.py              # Standalone 16-prompt zero-leakage calibration script
│   ├── kalsea_v2_calib_flux.pt        # Precomputed 16.09 MB fp32 calibration bundle for FLUX.1-dev
│   ├── prompts_calib16.txt            # 16 disjoint calibration prompts (seeds 1000..1015)
│   └── prompts_dev24.txt              # 24 disjoint development prompts (seeds 2000..2023)
├── scripts/
│   ├── generate_flux.py               # Single & batch CLI image generation
│   └── eval_drawbench200.py           # Full DrawBench-200 runner + PSNR/SSIM/LPIPS + bootstrap CIs
└── results/
    ├── drawbench200_summary.json         # Verified paired comparison (Calibrated 4D-SCMOGP vs KalSea v0.2)
    ├── drawbench200_fidelity.json        # Per-image PSNR/SSIM/LPIPS (Calibrated 4D-SCMOGP, 200 prompts)
    ├── drawbench200_online_summary.json  # Verified paired comparison (Zero-Calib Online FR-MGP vs KalSea v0.2)
    └── drawbench200_online_fidelity.json # Per-image PSNR/SSIM/LPIPS (Zero-Calib Online FR-MGP, 200 prompts)
```
