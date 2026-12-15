#!/usr/bin/env python3
"""Reproducible DrawBench-200 generation, fidelity scoring, and paired bootstrap statistics for KalSea-v2.

Metric definitions match the official KalSea benchmark bit-for-bit:
  - PSNR: 8-bit RGB (data_range=255)
  - SSIM: scikit-image structural_similarity (win_size=7, channel_axis=-1, data_range=255)
  - LPIPS: AlexNet (lpips.LPIPS(net='alex'), inputs scaled to [-1, 1])
  - Latency: mean per-image time from stats_rank*.jsonl excluding the warm-up image (idx=0 per rank)
  - Paired statistics: 10,000-resample paired bootstrap 95% CIs, win rates, worst-10 / worst-25 PSNR,
    paired t-test, and Wilcoxon signed-rank test.

Examples:
  # 1) Generate all KalSea-v2 presets (and optionally the 50-step uncached reference)
  python scripts/eval_drawbench200.py --generate --gen_ref \
      --prompts /path/to/DrawBench200.txt --out_root ./runs_drawbench200 --presets 13 18 20 21 sea13

  # 2) Score runs against reference and optionally compare against baseline fidelity JSON(s)
  python scripts/eval_drawbench200.py --score \
      --ref_dir ./runs_drawbench200/ref --out_root ./runs_drawbench200 --presets 13 18 20 21 sea13 \
      --baseline_json /path/to/kalsea_fidelity.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from kalsea_v2 import DEFAULT_CALIB_PATH, SCHEDULES, KalSeaV2Cache, KalSeaV2Engine


def load_rgb(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


def _psnr_ssim_pair(pair: tuple[str, str]) -> tuple[float, float]:
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    a, b = load_rgb(pair[0]), load_rgb(pair[1])
    return (
        float(peak_signal_noise_ratio(a, b, data_range=255)),
        float(structural_similarity(a, b, channel_axis=-1, data_range=255, win_size=7)),
    )


def read_run_stats(run_dir: str) -> tuple[float | None, float | None]:
    rows = []
    for p in glob.glob(os.path.join(run_dir, "stats_rank*.jsonl")):
        with open(p) as f:
            rows.extend(json.loads(line) for line in f if line.strip())
    if not rows:
        return None, None
    nfe = float(np.mean([r["nfe"] for r in rows]))
    if len(rows) <= len({r["rank"] for r in rows}):
        return nfe, None
    first = {}
    for r in sorted(rows, key=lambda x: x["idx"]):
        first.setdefault(r["rank"], r["idx"])
    lat = [r["latency"] for r in rows if r["idx"] != first[r["rank"]]]
    return nfe, float(np.mean(lat))


def paired_bootstrap_ci(diff: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def run_generation(args: argparse.Namespace) -> None:
    import torch
    from diffusers import DiffusionPipeline

    with open(args.prompts) as f:
        prompts = [line.strip() for line in f if line.strip()]
    dev = torch.device(args.device)
    os.makedirs(args.out_root, exist_ok=True)

    pipe = DiffusionPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(dev)
    pipe.set_progress_bar_config(disable=True)

    def _run_one(run_name: str, cache: KalSeaV2Cache | None) -> None:
        run_dir = os.path.join(args.out_root, run_name)
        os.makedirs(run_dir, exist_ok=True)
        stats_path = os.path.join(run_dir, "stats_rank0.jsonl")
        if cache is not None:
            cache.attach(pipe)
        torch.cuda.reset_peak_memory_stats(dev)
        lats, nfes = [], []
        t_start = time.perf_counter()
        with open(stats_path, "w") as sf:
            for idx, prompt in enumerate(prompts):
                if cache is not None:
                    cache.reset()
                gen = torch.Generator(device=dev).manual_seed(idx)
                torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                img = pipe(
                    prompt=prompt,
                    num_inference_steps=50,
                    height=1024,
                    width=1024,
                    guidance_scale=3.5,
                    max_sequence_length=512,
                    generator=gen,
                ).images[0]
                torch.cuda.synchronize(dev)
                lat = time.perf_counter() - t0
                nfe = int(cache.nfe) if cache is not None else 50
                img.save(os.path.join(run_dir, f"{idx:05d}.png"))
                sf.write(json.dumps({"idx": idx, "nfe": nfe, "latency": float(lat), "rank": 0}) + "\n")
                sf.flush()
                lats.append(lat)
                nfes.append(nfe)
                if (idx + 1) in (50, 100, 150, len(prompts)):
                    w_lat = np.mean(lats[1:]) if len(lats) > 1 else lats[0]
                    print(
                        f"  [{run_name:>14}] {idx + 1:3d}/{len(prompts)} | NFE={np.mean(nfes):5.2f} "
                        f"| lat={w_lat:.3f}s | elapsed={time.perf_counter() - t_start:.1f}s",
                        flush=True,
                    )
        peak_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
        if cache is not None:
            cache.detach()
        print(f"==> DONE [{run_name}] NFE={np.mean(nfes):.2f} | lat={np.mean(lats[1:]):.3f}s | peak_VRAM={peak_gb:.2f} GiB", flush=True)

    if args.gen_ref:
        _run_one("ref", None)

    engine = KalSeaV2Engine(calib_path=args.calib, device=dev)
    for preset in args.presets:
        key = int(preset) if preset.isdigit() else preset
        cache = KalSeaV2Cache(engine, nfe=key)
        _run_one(f"kalsea_v2_{preset}", cache)


def run_scoring(args: argparse.Namespace) -> None:
    import lpips
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    loss_fn = lpips.LPIPS(net="alex", verbose=False).to(dev)

    def to_t(arr: np.ndarray) -> torch.Tensor:
        return (torch.from_numpy(arr).permute(2, 0, 1).float() / 127.5 - 1.0).unsqueeze(0).to(dev)

    ref_dir = args.ref_dir or os.path.join(args.out_root, "ref")
    _, ref_lat = read_run_stats(ref_dir)
    results = {}

    with ProcessPoolExecutor(args.workers) as pool:
        for preset in args.presets:
            run_name = f"kalsea_v2_{preset}"
            run_dir = os.path.join(args.out_root, run_name)
            names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(run_dir, "*.png")))
            pairs = [(os.path.join(ref_dir, n), os.path.join(run_dir, n)) for n in names]
            ps_ss = list(pool.map(_psnr_ssim_pair, pairs, chunksize=4))
            lps = []
            with torch.no_grad():
                for ra, rb in pairs:
                    lps.append(float(loss_fn(to_t(load_rgb(ra)), to_t(load_rgb(rb)))))
            nfe, lat = read_run_stats(run_dir)
            per = {n: {"psnr": p, "ssim": s, "lpips": l} for n, (p, s), l in zip(names, ps_ss, lps)}
            r = {
                "n": len(names),
                "psnr": float(np.mean([x[0] for x in ps_ss])),
                "ssim": float(np.mean([x[1] for x in ps_ss])),
                "lpips": float(np.mean(lps)),
                "nfe": nfe,
                "latency": lat,
                "speedup": (ref_lat / lat) if (ref_lat and lat) else None,
                "per_image": per,
            }
            results[run_name] = r
            print(
                f"{run_name:>14}: n={r['n']} PSNR={r['psnr']:.2f} SSIM={r['ssim']:.4f} "
                f"LPIPS={r['lpips']:.4f} NFE={nfe or 0:.2f} lat={lat or 0:.3f}s",
                flush=True,
            )

    fidelity_out = os.path.join(args.out_root, "drawbench200_fidelity.json")
    with open(fidelity_out, "w") as f:
        json.dump(results, f, indent=1)
    print(f"Saved {fidelity_out}", flush=True)

    if args.baseline_json:
        from scipy import stats

        base = {}
        for bp in args.baseline_json:
            with open(bp) as f:
                base.update(json.load(f))

        def find_key(d: dict, suffix: str) -> str:
            for k in d:
                if k.endswith(suffix):
                    return k
            raise KeyError(f"Key ending with {suffix!r} not found in {list(d.keys())}")

        default_pairs = [
            ("13 NFE (kalsea_v2_13 vs kalsea_0.6)", "kalsea_v2_13", "kalsea_0.6"),
            ("13 NFE Exact Gate (kalsea_v2_sea13 vs kalsea_0.6)", "kalsea_v2_sea13", "kalsea_0.6"),
            ("18 NFE (kalsea_v2_18 vs kalsea_0.37)", "kalsea_v2_18", "kalsea_0.37"),
            ("20 NFE (kalsea_v2_20 vs kalsea_0.3)", "kalsea_v2_20", "kalsea_0.3"),
            ("21 NFE (kalsea_v2_21 vs kalsea_0.3)", "kalsea_v2_21", "kalsea_0.3"),
        ]
        summary = {}
        for title, ok, bsuf in default_pairs:
            if ok not in results:
                continue
            try:
                kk = find_key(base, bsuf)
            except KeyError:
                continue
            od, kd = results[ok], base[kk]
            imgs = sorted(od["per_image"].keys())
            op = np.array([od["per_image"][m]["psnr"] for m in imgs])
            kp = np.array([kd["per_image"][m]["psnr"] for m in imgs])
            os_ = np.array([od["per_image"][m]["ssim"] for m in imgs])
            ks_ = np.array([kd["per_image"][m]["ssim"] for m in imgs])
            ol = np.array([od["per_image"][m]["lpips"] for m in imgs])
            kl = np.array([kd["per_image"][m]["lpips"] for m in imgs])

            dp, dp_lo, dp_hi = paired_bootstrap_ci(op - kp)
            ds, ds_lo, ds_hi = paired_bootstrap_ci(os_ - ks_)
            dl, dl_lo, dl_hi = paired_bootstrap_ci(ol - kl)
            _, p_t = stats.ttest_rel(op, kp)
            _, p_w = stats.wilcoxon(op - kp)
            print(
                f"\n[{title}]\n"
                f"  PSNR:  {od['psnr']:.2f} vs {kd['psnr']:.2f} dB ({dp:+.2f}, 95% CI [{dp_lo:+.2f}, {dp_hi:+.2f}], "
                f"win={np.mean(op > kp) * 100:.1f}%, p_t={p_t:.2e}, p_w={p_w:.2e})\n"
                f"  SSIM:  {od['ssim']:.4f} vs {kd['ssim']:.4f} ({ds:+.4f}, 95% CI [{ds_lo:+.4f}, {ds_hi:+.4f}])\n"
                f"  LPIPS: {od['lpips']:.4f} vs {kd['lpips']:.4f} ({dl:+.4f}, 95% CI [{dl_lo:+.4f}, {dl_hi:+.4f}])"
            )
            summary[title] = {
                "ours": {
                    "nfe": od["nfe"],
                    "latency": od["latency"],
                    "psnr": od["psnr"],
                    "med_psnr": float(np.median(op)),
                    "w10": float(np.mean(np.sort(op)[:10])),
                    "w25": float(np.mean(np.sort(op)[:25])),
                    "ssim": od["ssim"],
                    "lpips": od["lpips"],
                },
                "kalsea": {
                    "nfe": kd["nfe"],
                    "latency": kd["latency"],
                    "psnr": kd["psnr"],
                    "med_psnr": float(np.median(kp)),
                    "w10": float(np.mean(np.sort(kp)[:10])),
                    "w25": float(np.mean(np.sort(kp)[:25])),
                    "ssim": kd["ssim"],
                    "lpips": kd["lpips"],
                },
                "delta": {
                    "psnr": dp,
                    "psnr_ci": [dp_lo, dp_hi],
                    "psnr_win": float(np.mean(op > kp) * 100.0),
                    "p_ttest": float(p_t),
                    "p_wilcoxon": float(p_w),
                    "ssim": ds,
                    "ssim_ci": [ds_lo, ds_hi],
                    "ssim_win": float(np.mean(os_ > ks_) * 100.0),
                    "lpips": dl,
                    "lpips_ci": [dl_lo, dl_hi],
                    "lpips_win": float(np.mean(ol < kl) * 100.0),
                },
            }
        summary_out = os.path.join(args.out_root, "drawbench200_summary.json")
        with open(summary_out, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved {summary_out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="DrawBench-200 benchmark runner and scorer for KalSea-v2.")
    ap.add_argument("--generate", action="store_true", help="Run FLUX.1-dev image generation.")
    ap.add_argument("--score", action="store_true", help="Compute PSNR, SSIM, LPIPS, and paired bootstrap stats.")
    ap.add_argument("--gen_ref", action="store_true", help="Also generate uncached 50-step reference images.")
    ap.add_argument("--prompts", type=str, default=None, help="Path to DrawBench200.txt (required for --generate).")
    ap.add_argument("--ref_dir", type=str, default=None, help="Directory with 00000.png..00199.png uncached reference.")
    ap.add_argument("--out_root", type=str, default="./drawbench200_runs")
    ap.add_argument("--presets", nargs="+", default=["13", "18", "20", "21", "sea13"])
    ap.add_argument("--calib", type=str, default=DEFAULT_CALIB_PATH)
    ap.add_argument("--model", type=str, default="black-forest-labs/FLUX.1-dev")
    ap.add_argument("--baseline_json", nargs="*", default=None, help="Optional baseline fidelity JSON file(s) for paired CIs.")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    if not args.generate and not args.score:
        ap.error("Specify at least one of --generate or --score.")
    if args.generate:
        if not args.prompts:
            ap.error("--prompts is required with --generate.")
        run_generation(args)
    if args.score:
        run_scoring(args)


if __name__ == "__main__":
    main()
