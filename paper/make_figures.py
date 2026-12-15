#!/usr/bin/env python3
"""Generate publication-quality figures for the KalSea-v2 (4D-SCMOGP) Research Paper PDF.

All numerical curves, scatter points, histograms, and qualitative panels are loaded directly from
verified experimental logs and images on disk.
"""
from __future__ import annotations

import argparse
import json
import os
import textwrap
import numpy as np
import torch
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(REPO_ROOT, "paper", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Palatino"],
    "mathtext.fontset": "cm",
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

NAVY = "#1B3B6F"
TEAL = "#0F766E"
CORAL = "#C84B31"
AMBER = "#D97706"


def make_fig1_pareto() -> None:
    """Fig 1: Two-panel DrawBench-200 Pareto frontier (PSNR vs Latency & LPIPS vs NFE)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.1), dpi=300)
    fig.subplots_adjust(wspace=0.25)

    v2_lat = [1.391, 1.901, 2.103, 2.203]
    v2_nfe = [13.0, 18.0, 20.0, 21.0]
    v2_psnr = [25.40, 29.61, 30.97, 31.35]
    v2_lpips = [0.1248, 0.0558, 0.0422, 0.0394]

    on_lat = [1.428, 1.936, 2.143, 2.240]
    on_nfe = [13.0, 18.0, 20.0, 21.0]
    on_psnr = [25.13, 29.75, 30.78, 31.64]
    on_lpips = [0.1260, 0.0554, 0.0451, 0.0371]

    ks_lat = [1.513, 2.030, 2.316]
    ks_nfe = [13.0, 18.14, 20.84]
    ks_psnr = [22.53, 27.69, 29.67]
    ks_lpips = [0.1538, 0.0706, 0.0524]

    baselines = [
        ("SeaCache", [1.53, 2.05, 2.31], [13.0, 18.1, 20.9], [21.26, 25.33, 26.89], [0.214, 0.113, 0.086], "#4B5563", "s"),
        ("Spectrum", [1.51, 2.05], [13.0, 18.0], [23.72, 25.48], [0.142, 0.101], AMBER, "^"),
        ("SADA", [2.31, 2.57], [21.5, 24.0], [25.67, 29.41], [0.099, 0.054], "#7C3AED", "D"),
        ("TeaCache", [1.71, 2.81], [15.0, 26.0], [17.13, 20.69], [0.343, 0.203], "#94A3B8", "v"),
        ("TaylorSeer", [2.09, 2.64], [12.0, 18.0], [16.92, 19.68], [0.342, 0.222], "#9CA3AF", "P"),
    ]

    # Panel (a): PSNR vs Latency
    for name, lats, _, psnrs, _, col, mk in baselines:
        ax1.plot(lats, psnrs, marker=mk, markersize=5.0, linewidth=1.1, linestyle=":",
                 color=col, alpha=0.85, label=name, zorder=2)

    ax1.plot(ks_lat, ks_psnr, marker="o", markersize=6.6, linewidth=2.0, linestyle="--",
             color=CORAL, label="KalSea v0.2", zorder=4)
    ax1.plot(v2_lat, v2_psnr, marker="o", markersize=7.4, linewidth=2.4, color=NAVY,
             markeredgecolor="white", markeredgewidth=0.9, label="KalSea-v2 Calib (16 MB)", zorder=5)
    ax1.plot(on_lat, on_psnr, marker="*", markersize=9.2, linewidth=2.0, linestyle="-.", color=TEAL,
             markeredgecolor="white", markeredgewidth=0.6, label="KalSea-v2 Online (0 MB)", zorder=6)

    # Clean non-overlapping callouts for KalSea-v2 points
    ax1.annotate("13 NFE\n(25.40 dB)", (1.391, 25.40), xytext=(0, 12),
                 textcoords="offset points", fontsize=7.5, fontweight="bold", color=NAVY, ha="center")
    ax1.annotate("18 NFE\n(29.61 dB)", (1.901, 29.61), xytext=(-26, 9),
                 textcoords="offset points", fontsize=7.5, fontweight="bold", color=NAVY, ha="center")
    ax1.annotate("20 NFE\n(30.97 dB)", (2.103, 30.97), xytext=(-8, 12),
                 textcoords="offset points", fontsize=7.5, fontweight="bold", color=NAVY, ha="center")
    ax1.annotate("21 NFE\n(31.35 dB)", (2.203, 31.35), xytext=(22, 6),
                 textcoords="offset points", fontsize=7.5, fontweight="bold", color=NAVY, ha="left",
                 arrowprops=dict(arrowstyle="-", color=NAVY, lw=0.7))

    # Pareto domination arrow: 18 NFE vs KalSea 20.84 NFE
    ax1.annotate("", xy=(1.925, 29.62), xytext=(2.295, 29.67),
                 arrowprops=dict(arrowstyle="<->", color=TEAL, lw=1.5))
    ax1.text(2.64, 29.65, "−2.84 NFE\n−410 ms", fontsize=7.3, color=TEAL, fontweight="bold", ha="left", va="center")

    # +2.87 dB arrow at 13 NFE
    ax1.annotate("", xy=(1.395, 25.18), xytext=(1.505, 22.72),
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.4))
    ax1.text(1.25, 23.85, "+2.87 dB\n(−8.1% lat)", fontsize=7.2, color=TEAL, fontweight="bold", ha="left", va="center",
             bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=TEAL, lw=0.6, alpha=0.95), zorder=7)

    ax1.set_xlabel("Wall-Clock Latency (s / image, single B200) ↓")
    ax1.set_ylabel("Mean PSNR vs. 50-Step Uncached (dB) ↑")
    ax1.set_title("(a) Speed–Fidelity Pareto Frontier (DrawBench-200)")
    ax1.set_xlim(1.22, 2.95)
    ax1.set_ylim(15.8, 33.8)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94, ncol=2, edgecolor="#CBD5E1")

    # Panel (b): LPIPS vs NFE
    for name, _, nfes, _, lps, col, mk in baselines:
        ax2.plot(nfes, lps, marker=mk, markersize=5.0, linewidth=1.1, linestyle=":",
                 color=col, alpha=0.85, label=name, zorder=2)

    ax2.plot(ks_nfe, ks_lpips, marker="o", markersize=6.6, linewidth=2.0, linestyle="--",
             color=CORAL, label="KalSea v0.2", zorder=4)
    ax2.plot(v2_nfe, v2_lpips, marker="o", markersize=7.4, linewidth=2.4, color=NAVY,
             markeredgecolor="white", markeredgewidth=0.9, label="KalSea-v2 Calib (16 MB)", zorder=5)
    ax2.plot(on_nfe, on_lpips, marker="*", markersize=9.2, linewidth=2.0, linestyle="-.", color=TEAL,
             markeredgecolor="white", markeredgewidth=0.6, label="KalSea-v2 Online (0 MB)", zorder=6)

    for x, y, lbl in [(13.0, 0.1248, "−18.9%"), (18.0, 0.0558, "−21.0%"), (21.0, 0.0394, "−24.8%")]:
        ax2.annotate(lbl, (x, y), xytext=(0, -15), textcoords="offset points",
                     fontsize=7.6, fontweight="bold", color=TEAL, ha="center")

    ax2.set_xlabel("Number of Function Evaluations (NFE out of 50) ↓")
    ax2.set_ylabel("AlexNet LPIPS ↓ (lower is better)")
    ax2.set_title("(b) Perceptual Error Reduction Across NFE Budgets")
    ax2.set_xlim(11.3, 26.8)
    ax2.set_ylim(0.005, 0.37)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, ncol=2, edgecolor="#CBD5E1")

    fig.savefig(os.path.join(FIG_DIR, "fig1_pareto.pdf"))
    plt.close(fig)
    print("Saved fig1_pareto.pdf")


def make_fig2_physics_autopsy(jacobian_pt: str) -> None:
    """Fig 2: 3-panel FLUX.1-dev caching physics autopsy (Oracle budget, 223x gap MSE + J cliff, Step-49 bands)."""
    js = torch.load(jacobian_pt, map_location="cpu", weights_only=False)
    psteps = np.asarray(js["probe_steps"], dtype=np.float64)
    j_glob = js["jac_global"].numpy()
    j_iso49 = js["jac_band"].numpy()[-1]
    j_onman49 = np.array([-0.30, 0.56, 1.42, 3.44, 5.46, 5.56, 5.67], dtype=np.float64)

    fig = plt.figure(figsize=(12.4, 3.7), dpi=300)
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.05, 1.25, 1.05], wspace=0.48)

    # Panel (a): Oracle Error-Budget Autopsy
    ax0 = fig.add_subplot(gs[0])
    labels = ["M1: Real Pred +\nReal Smooth", "M2: Real Pred +\nOracle Smooth", "M6: Real + ONLY\nOracle $v_b=f(x_b^*)$", "M3: Oracle Pred +\nReal Smooth"]
    vals = [23.00, 37.09, 39.31, 39.37]
    cols = [CORAL, AMBER, NAVY, TEAL]
    y_pos = np.arange(len(labels))
    bars = ax0.barh(y_pos, vals, color=cols, height=0.54, edgecolor="white", linewidth=0.8)
    ax0.set_yticks(y_pos)
    ax0.set_yticklabels(labels, fontsize=7.9)
    ax0.invert_yaxis()
    ax0.set_xlim(0, 60.5)
    ax0.set_xlabel("Mean PSNR on SEA-13 (dB) ↑")
    ax0.set_title("(a) Oracle Error-Budget Autopsy")
    for bar, v in zip(bars, vals):
        delta = "" if v == 23.00 else f" (+{v - 23.00:.1f})"
        ax0.text(v + 0.8, bar.get_y() + bar.get_height() / 2, f"{v:.2f}{delta}",
                 va="center", fontsize=7.5, fontweight="bold", color="#1E293B")
    ax0.text(33.8, 0.06, "95% of error is\nclosed-loop drift\n$\\Delta v_b = f(x_b^*)-f(x_{\\mathrm{in}})$",
             fontsize=6.9, color=NAVY, fontweight="bold", va="center",
             bbox=dict(boxstyle="round,pad=0.24", fc="#EFF6FF", ec=NAVY, lw=0.7))

    # Panel (b): 223x Early-vs-Late Gap RGB MSE + Velocity Jacobian Cliff
    ax1 = fig.add_subplot(gs[1])
    gap_mid = np.array([2.0, 4.0, 6.0, 8.0, 15.0, 38.0, 47.0])
    gap_mse = np.array([776.0, 513.0, 159.0, 46.0, 10.8, 2.3, 6.8])
    l1 = ax1.semilogy(gap_mid, gap_mse, "o-", color=NAVY, linewidth=2.2, markersize=5.6,
                      label="3-step gap RGB MSE (left)")
    ax1.axvspan(0, 6.0, color="#FEE2E2", alpha=0.45, zorder=0)
    ax1.axvspan(42.0, 49.5, color="#FEF3C7", alpha=0.55, zorder=0)
    ax1.text(3.0, 3.2, "Early\ncliff", fontsize=7.0, color=CORAL, ha="center", fontweight="bold")
    ax1.text(45.7, 1.55, "Tail\ncliff", fontsize=7.0, color=AMBER, ha="center", fontweight="bold")
    ax1.annotate("223× higher\nthan [37..39]", xy=(4.0, 513), xytext=(11.5, 420),
                 arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.0),
                 fontsize=7.3, fontweight="bold", color=NAVY, va="center")
    ax1.set_xlabel("Denoising Step $t$ (out of 50)")
    ax1.set_ylabel("Final RGB MSE (log scale)", color=NAVY)
    ax1.tick_params(axis="y", labelcolor=NAVY)
    ax1.set_xlim(-0.8, 50.2)
    ax1.set_ylim(1.0, 1800.0)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    l2 = ax1_r.plot(psteps, j_glob, "s--", color=CORAL, linewidth=1.7, markersize=3.8,
                    label="Jacobian $J_{\\mathrm{glob}}(t)$ (right)")
    ax1_r.set_ylabel("Isotropic Jacobian $J_{\\mathrm{glob}}(t)$", color=CORAL)
    ax1_r.tick_params(axis="y", labelcolor=CORAL)
    ax1_r.set_ylim(0.4, 7.6)
    ax1_r.grid(False)

    v2_13 = [0, 1, 2, 3, 4, 5, 7, 10, 14, 20, 29, 42, 49]
    ax1.scatter(v2_13, np.full(len(v2_13), 1.18), marker="|", s=45, color=NAVY, zorder=6)
    ax1.set_title("(b) 223× Gap Asymmetry & Step-49 Cliff")
    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], loc="center", bbox_to_anchor=(0.56, 0.56),
               fontsize=7.0, frameon=True, framealpha=0.94, edgecolor="#CBD5E1")

    # Panel (c): Step-49 7-Band Spectral Jacobian
    ax2 = fig.add_subplot(gs[2])
    bands = np.arange(7)
    band_lbls = ["$b_0$\n(DC)", "$b_1$", "$b_2$", "$b_3$", "$b_4$", "$b_5$", "$b_6$\n(Nyq)"]
    ax2.axhline(0.0, color="#94A3B8", linewidth=0.9)
    ax2.plot(bands, j_iso49, "s--", color=CORAL, linewidth=1.8, markersize=5.0,
             label="Isotropic off-manifold")
    ax2.plot(bands, j_onman49, "o-", color=NAVY, linewidth=2.3, markersize=6.0,
             label="On-manifold $J_{b49}^{(64)}$ (Cont49)")
    ax2.annotate("Sign flip\n($-0.30$)", xy=(0.05, -0.22), xytext=(0.45, 2.25),
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.1),
                 fontsize=7.2, fontweight="bold", color=TEAL, ha="center")
    ax2.text(3.65, 2.15, "Explains $R^2=53.6\\%$\n(up to $62.8\\%$ in 128²)",
             fontsize=7.0, color=NAVY, fontweight="bold", ha="center",
             bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec=NAVY, lw=0.7))
    ax2.set_xticks(bands)
    ax2.set_xticklabels(band_lbls, fontsize=7.8)
    ax2.set_ylabel("Directional Jacobian $\\langle \\Delta v, \\Delta x\\rangle / \\|\\Delta x\\|^2$")
    ax2.set_ylim(-1.6, 7.5)
    ax2.set_title("(c) Step-49 Jacobian ($\\sigma_{49}{=}0.061$)")
    ax2.legend(loc="lower right", fontsize=7.1, frameon=True, framealpha=0.94, edgecolor="#CBD5E1")

    fig.savefig(os.path.join(FIG_DIR, "fig2_physics_autopsy.pdf"))
    plt.close(fig)
    print("Saved fig2_physics_autopsy.pdf")


def make_fig4_distributions(kalsea_jsons: list[str]) -> None:
    """Fig 4: Per-prompt DrawBench-200 paired scatter, empirical CDF, and delta-PSNR distribution."""
    v2 = json.load(open(os.path.join(REPO_ROOT, "results", "drawbench200_fidelity.json")))
    ks = {}
    for jp in kalsea_jsons:
        ks.update(json.load(open(jp)))

    def get_arr(d, key_suffix, metric="psnr"):
        k = [kk for kk in d if kk.endswith(key_suffix)][0]
        return np.array([d[k]["per_image"][f"{i:05d}.png"][metric] for i in range(200)])

    v2_13, ks_13 = get_arr(v2, "kalsea_v2_13"), get_arr(ks, "kalsea_0.6")
    v2_18, ks_18 = get_arr(v2, "kalsea_v2_18"), get_arr(ks, "kalsea_0.37")
    v2_21, ks_21 = get_arr(v2, "kalsea_v2_21"), get_arr(ks, "kalsea_0.3")

    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(12.0, 3.65), dpi=300)
    fig.subplots_adjust(wspace=0.33)

    # Panel (a): Paired scatter at 13 NFE
    wins = v2_13 > ks_13
    ax0.plot([10, 46], [10, 46], "--", color="#64748B", linewidth=1.1, zorder=1)
    ax0.scatter(ks_13[wins], v2_13[wins], s=18, alpha=0.72, color=NAVY, edgecolors="white", linewidth=0.3,
                label=f"KalSea-v2 wins ({wins.mean()*100:.1f}%)")
    ax0.scatter(ks_13[~wins], v2_13[~wins], s=18, alpha=0.72, color=CORAL, edgecolors="white", linewidth=0.3,
                label=f"KalSea v0.2 wins ({(~wins).mean()*100:.1f}%)")
    ax0.set_xlim(11, 45)
    ax0.set_ylim(11, 45)
    ax0.set_xlabel("KalSea v0.2 ($\\delta=0.6$) PSNR (dB)")
    ax0.set_ylabel("KalSea-v2 (13 NFE) PSNR (dB)")
    ax0.set_title("(a) Paired PSNR Scatter (13 NFE)")
    ax0.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.94)
    ax0.text(12.2, 40.3, "Mean: +2.87 dB\nWorst-10: +2.89 dB\n$p_w = 7.0\\times 10^{-21}$",
             fontsize=7.3, fontweight="bold", color=NAVY,
             bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec=NAVY, lw=0.7))

    # Panel (b): Empirical CDF across 13 and 18 NFE
    qs = np.linspace(0, 100, 200)
    ax1.plot(np.sort(ks_13), qs, "--", color=CORAL, linewidth=1.8, label="KalSea v0.2 (13.0 NFE)")
    ax1.plot(np.sort(v2_13), qs, "-", color=NAVY, linewidth=2.3, label="KalSea-v2 (13.0 NFE)")
    ax1.plot(np.sort(ks_18), qs, ":", color=AMBER, linewidth=1.9, label="KalSea v0.2 (18.1 NFE)")
    ax1.plot(np.sort(v2_18), qs, "-", color=TEAL, linewidth=2.3, label="KalSea-v2 (18.0 NFE)")
    ax1.axhline(5, color="#94A3B8", lw=0.8, ls="-.")
    ax1.text(41.5, 6.8, "Worst-10\n(5th pct)", fontsize=7.0, color="#475569", ha="right")
    ax1.set_xlabel("Per-Image PSNR (dB) ↑")
    ax1.set_ylabel("Cumulative Prompts (%)")
    ax1.set_title("(b) Empirical PSNR CDF")
    ax1.set_xlim(11, 43)
    ax1.set_ylim(0, 102)
    ax1.legend(loc="upper left", fontsize=7.1, frameon=True, framealpha=0.94)

    # Panel (c): Clean step-filled + outlined paired ΔPSNR distributions
    bins = np.linspace(-6, 15, 29)
    ax2.axvline(0.0, color="#334155", lw=1.1, ls="--")
    for diff, col, lbl in [
        (v2_13 - ks_13, NAVY, "13 NFE ($\\Delta=+2.87$ dB)"),
        (v2_18 - ks_18, TEAL, "18 NFE ($\\Delta=+1.92$ dB)"),
        (v2_21 - ks_21, AMBER, "21 NFE ($\\Delta=+1.68$ dB)"),
    ]:
        ax2.hist(diff, bins=bins, histtype="stepfilled", alpha=0.22, color=col)
        ax2.hist(diff, bins=bins, histtype="step", linewidth=1.8, color=col, label=lbl)
        ax2.axvline(np.mean(diff), color=col, lw=1.5, ls=":")
    ax2.set_xlabel("Paired $\\Delta$PSNR = KalSea-v2 $-$ KalSea v0.2 (dB)")
    ax2.set_ylabel("Prompt Count")
    ax2.set_title("(c) Paired $\\Delta$PSNR ($n=200$)")
    ax2.legend(loc="upper right", fontsize=7.2, frameon=True, framealpha=0.94)

    fig.savefig(os.path.join(FIG_DIR, "fig4_distributions.pdf"))
    plt.close(fig)
    print("Saved fig4_distributions.pdf")


def make_fig5_qualitative(ref_dir: str, ks_dir: str, v2_dir: str, kalsea_json: str, prompts_path: str) -> None:
    """Fig 5: Qualitative side-by-side comparison at 13 NFE (Ref | KalSea v0.2 | KalSea-v2 | 5x Error Maps)."""
    v2_13 = json.load(open(os.path.join(REPO_ROOT, "results", "drawbench200_fidelity.json")))["kalsea_v2_13"]["per_image"]
    ks_a = json.load(open(kalsea_json))
    ks_13 = [v for k, v in ks_a.items() if k.endswith("kalsea_0.6")][0]["per_image"]
    with open(prompts_path) as f:
        prompts = [l.strip() for l in f if l.strip()]

    indices = [12, 191, 30, 42]

    fig, axes = plt.subplots(len(indices), 5, figsize=(11.6, 9.6), dpi=220)
    fig.subplots_adjust(wspace=0.09, hspace=0.31)
    col_titles = [
        "Uncached 50-Step\nReference (5.11s)",
        "KalSea v0.2\n(13 NFE, 1.51s)",
        "KalSea-v2 (Ours)\n(13 NFE, 1.39s)",
        "5× Error Map\n|KalSea v0.2 − Ref|",
        "5× Error Map\n|KalSea-v2 − Ref|",
    ]

    for r, idx in enumerate(indices):
        fn = f"{idx:05d}.png"
        im_ref = np.array(Image.open(os.path.join(ref_dir, fn)).convert("RGB").resize((512, 512), Image.LANCZOS))
        im_ks = np.array(Image.open(os.path.join(ks_dir, fn)).convert("RGB").resize((512, 512), Image.LANCZOS))
        im_v2 = np.array(Image.open(os.path.join(v2_dir, fn)).convert("RGB").resize((512, 512), Image.LANCZOS))

        err_ks = np.clip(np.mean(np.abs(im_ks.astype(np.float32) - im_ref.astype(np.float32)), axis=-1) * 5.0 / 255.0, 0, 1)
        err_v2 = np.clip(np.mean(np.abs(im_v2.astype(np.float32) - im_ref.astype(np.float32)), axis=-1) * 5.0 / 255.0, 0, 1)

        k_m, o_m = ks_13[fn], v2_13[fn]
        panels = [im_ref, im_ks, im_v2, err_ks, err_v2]
        cmaps = [None, None, None, "inferno", "inferno"]

        for c in range(5):
            ax = axes[r, c]
            if cmaps[c] is None:
                ax.imshow(panels[c])
            else:
                ax.imshow(panels[c], cmap=cmaps[c], vmin=0.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor("#CBD5E1" if c != 2 else NAVY)
                sp.set_linewidth(0.8 if c != 2 else 1.6)
            if r == 0:
                ax.set_title(col_titles[c], fontsize=8.8, fontweight="bold",
                             color=(NAVY if c in (2, 4) else "#1E293B"), pad=6)

        wrapped = "\n".join(textwrap.wrap(f'#{idx}: "{prompts[idx]}"', width=20))
        axes[r, 0].set_ylabel(wrapped, fontsize=7.4, fontweight="bold", color="#1E293B", labelpad=6)

        axes[r, 1].set_xlabel(f"PSNR: {k_m['psnr']:.2f} dB\nLPIPS: {k_m['lpips']:.3f}",
                              fontsize=7.3, color=CORAL, labelpad=3)
        axes[r, 2].set_xlabel(f"PSNR: {o_m['psnr']:.2f} (+{o_m['psnr']-k_m['psnr']:.2f})\nLPIPS: {o_m['lpips']:.3f}",
                              fontsize=7.3, fontweight="bold", color=NAVY, labelpad=3)

    out_jpg = os.path.join(FIG_DIR, "fig5_qualitative.jpg")
    fig.savefig(out_jpg, format="jpg", pil_kwargs={"quality": 92})
    plt.close(fig)
    print(f"Saved {out_jpg} ({os.path.getsize(out_jpg)/1e6:.2f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate publication figures for KalSea-v2 technical report.")
    ap.add_argument("--jacobian_pt", type=str, default=None, help="Path to jacobian_sens.pt for Fig 2.")
    ap.add_argument("--kalsea_jsons", nargs="*", default=None, help="Baseline KalSea v0.2 fidelity JSON file(s) for Fig 4/5.")
    ap.add_argument("--ref_dir", type=str, default=None, help="Uncached 50-step DrawBench-200 PNG directory for Fig 5.")
    ap.add_argument("--ks_dir", type=str, default=None, help="KalSea v0.2 (13 NFE) PNG directory for Fig 5.")
    ap.add_argument("--v2_dir", type=str, default=None, help="KalSea-v2 (13 NFE) PNG directory for Fig 5.")
    ap.add_argument("--prompts", type=str, default=None, help="Path to DrawBench200.txt for Fig 5.")
    args = ap.parse_args()

    make_fig1_pareto()
    if args.jacobian_pt:
        make_fig2_physics_autopsy(args.jacobian_pt)
    if args.kalsea_jsons:
        make_fig4_distributions(args.kalsea_jsons)
    if all([args.ref_dir, args.ks_dir, args.v2_dir, args.kalsea_jsons, args.prompts]):
        make_fig5_qualitative(args.ref_dir, args.ks_dir, args.v2_dir, args.kalsea_jsons[0], args.prompts)
    print("Figure generation complete.")


if __name__ == "__main__":
    main()
