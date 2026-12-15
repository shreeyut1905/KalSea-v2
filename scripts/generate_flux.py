#!/usr/bin/env python3
"""Generate images with FLUX.1-dev accelerated by KalSea-v2 (4D-SCMOGP).

Examples:
  # Single prompt at 18 NFE (2.69x speedup, ~29.61 dB PSNR on DrawBench-200)
  python scripts/generate_flux.py --prompt "A red colored car." --nfe 18 --seed 0 --out_dir outputs/demo

  # Batch prompt file at 13 NFE (3.68x speedup, ~25.40 dB PSNR on DrawBench-200)
  python scripts/generate_flux.py --prompts_file calib/prompts_dev24.txt --nfe 13 --out_dir outputs/dev24_13
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from diffusers import DiffusionPipeline

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from kalsea_v2 import DEFAULT_CALIB_PATH, SCHEDULES, KalSeaV2Cache, KalSeaV2Engine, KalSeaV2OnlineCache


def parse_preset(val: str):
    if val in SCHEDULES:
        return val
    try:
        iv = int(val)
        if iv in SCHEDULES:
            return iv
    except ValueError:
        pass
    raise argparse.ArgumentTypeError(f"Unknown --nfe preset {val!r}. Choose from {list(SCHEDULES.keys())}.")


def main() -> None:
    ap = argparse.ArgumentParser(description="FLUX.1-dev image generation with KalSea-v2 (4D-SCMOGP).")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--prompt", type=str, help="Single text prompt.")
    grp.add_argument("--prompts_file", type=str, help="Text file with one prompt per line.")
    ap.add_argument("--nfe", type=str, default="18", help="Preset (13, 18, 20, 21, sea13) or any integer NFE with --online.")
    ap.add_argument("--online", action="store_true", help="Use 100%% online zero-calibration FR-MGP mode (0 MB calib file).")
    ap.add_argument("--schedule", type=str, default=None, help="Optional custom comma-separated anchor steps (e.g. 0,1,2,...,49).")
    ap.add_argument("--baseline_50", action="store_true", help="Run uncached 50-step FLUX.1-dev baseline.")
    ap.add_argument("--calib", type=str, default=DEFAULT_CALIB_PATH, help="Path to kalsea_v2_calib_flux.pt.")
    ap.add_argument("--model", type=str, default="black-forest-labs/FLUX.1-dev")
    ap.add_argument("--out_dir", type=str, default="outputs")
    ap.add_argument("--seed", type=int, default=0, help="Random seed (for --prompts_file, seed = seed + index).")
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--guidance", type=float, default=3.5)
    ap.add_argument("--alpha_R_mid", type=float, default=0.5)
    ap.add_argument("--pred_blend", type=float, default=0.5)
    ap.add_argument("--damp_tau", type=float, default=0.3)
    ap.add_argument("--no_cont49", action="store_true", help="Disable step-49 Band-Wiener Jacobian continuation.")
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    if args.prompt is not None:
        prompts = [args.prompt]
    else:
        with open(args.prompts_file) as f:
            prompts = [line.strip() for line in f if line.strip()]

    custom_sched = [int(x.strip()) for x in args.schedule.split(",")] if args.schedule else None
    dev = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    pipe = DiffusionPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(dev)
    pipe.set_progress_bar_config(disable=True)

    cache = None
    if not args.baseline_50:
        if args.online:
            nfe_int = 13 if args.nfe == "sea13" else int(args.nfe)
            sched_arg = SCHEDULES["sea13"] if (custom_sched is None and args.nfe == "sea13") else custom_sched
            cache = KalSeaV2OnlineCache(
                nfe=nfe_int,
                schedule=sched_arg,
                alpha_R_mid=args.alpha_R_mid,
                pred_blend=args.pred_blend,
                damp_tau=args.damp_tau,
                use_cont49=not args.no_cont49,
            ).attach(pipe)
            print(f"KalSea-v2 Online (FR-MGP, 0 MB zero-calib) active | target NFE={nfe_int}", flush=True)
        else:
            nfe_preset = parse_preset(args.nfe)
            engine = KalSeaV2Engine(calib_path=args.calib, device=dev)
            cache = KalSeaV2Cache(
                engine,
                nfe=nfe_preset if custom_sched is None else None,
                schedule=custom_sched,
                alpha_R_mid=args.alpha_R_mid,
                pred_blend=args.pred_blend,
                damp_tau=args.damp_tau,
                use_cont49=not args.no_cont49,
            ).attach(pipe)
            print(f"KalSea-v2 active | NFE={len(cache.schedule)} | schedule={cache.schedule}", flush=True)
    else:
        print("Running uncached 50-step FLUX.1-dev baseline.", flush=True)

    torch.cuda.reset_peak_memory_stats(dev)
    stats_path = os.path.join(args.out_dir, "stats_rank0.jsonl")
    lats, nfes = [], []

    with open(stats_path, "w") as sf:
        for idx, prompt in enumerate(prompts):
            if cache is not None:
                cache.reset()
            gen = torch.Generator(device=dev).manual_seed(args.seed + idx)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            img = pipe(
                prompt=prompt,
                num_inference_steps=50,
                height=args.height,
                width=args.width,
                guidance_scale=args.guidance,
                max_sequence_length=512,
                generator=gen,
            ).images[0]
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            lat = time.perf_counter() - t0
            nfe_used = int(cache.nfe) if cache is not None else 50

            out_png = os.path.join(args.out_dir, f"{idx:05d}.png")
            img.save(out_png)
            sf.write(json.dumps({"idx": idx, "nfe": nfe_used, "latency": float(lat), "rank": 0}) + "\n")
            sf.flush()
            lats.append(lat)
            nfes.append(nfe_used)
            print(f"[{idx + 1:3d}/{len(prompts)}] saved {out_png} | NFE={nfe_used} | lat={lat:.3f}s", flush=True)

    peak_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3) if dev.type == "cuda" else 0.0
    if cache is not None:
        cache.detach()
    warm_lat = float(np.mean(lats[1:])) if len(lats) > 1 else float(lats[0])
    print(f"Done: {len(prompts)} images | mean NFE={np.mean(nfes):.2f} | lat={warm_lat:.3f}s | peak VRAM={peak_gb:.2f} GiB")


if __name__ == "__main__":
    main()
