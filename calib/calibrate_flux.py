#!/usr/bin/env python3
"""Zero-leakage FLUX.1-dev calibration script for KalSea-v2 (4D-SCMOGP).

Collects strictly from 16 disjoint calibration prompts (calib/prompts_calib16.txt, seeds 1000..1015):
  1. Unpacked 128x128 10-band 2D-DCT scalar temporal Gram matrices G_sc [10, 50, 50].
  2. Unpacked 128x128 16x16 cross-channel + leak-free x_0 co-kriging Gram matrices G_f16_x0[4..9] [816, 816].
  3. Isotropic finite-difference Jacobian sensitivity J_norm_10 [50, 10] for Weak-Constraint 4D-Var drift noise R_b.
  4. On-manifold step-49 7-band directional Jacobian J_b49_64 [7] along realistic 6-step causal drift (Cont49).

Saves a compact ~16 MB fp32 bundle (calib/kalsea_v2_calib_flux.pt).
Runtime: ~2.5 minutes on a single GPU.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np
import torch
from diffusers import DiffusionPipeline

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from kalsea_v2.spectral import (
    BAND_EDGES_64,
    BAND_EDGES_128,
    band_index_map_64,
    dct_matrix,
    make_128_band_masks,
    unpack_128,
)


def load_prompts(path: str) -> list[str]:
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description="Calibrate KalSea-v2 (4D-SCMOGP) on FLUX.1-dev.")
    ap.add_argument("--prompts", default=os.path.join(REPO_ROOT, "calib", "prompts_calib16.txt"))
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "calib", "kalsea_v2_calib_flux.pt"))
    ap.add_argument("--model", default="black-forest-labs/FLUX.1-dev")
    ap.add_argument("--num_probe_prompts", type=int, default=4, help="Number of calib prompts for Jacobian probing.")
    ap.add_argument("--seed_offset", type=int, default=1000)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.perf_counter()
    prompts = load_prompts(args.prompts)
    seeds = [args.seed_offset + i for i in range(len(prompts))]
    n_tr = len(prompts)
    n_probe = min(args.num_probe_prompts, n_tr)
    dev = torch.device(args.device)

    print(f"Calibrating KalSea-v2 on {n_tr} prompts ({n_probe} Jacobian probes) using {args.model}...", flush=True)

    _, masks10_np = make_128_band_masks(BAND_EDGES_128)
    masks10_t = [torch.tensor(m, dtype=torch.long, device=dev) for m in masks10_np]
    D128 = dct_matrix(128, dev, torch.float32)
    D64 = dct_matrix(64, dev, torch.float32)
    bm64 = band_index_map_64(64, 64).to(dev)
    masks64_t = [torch.where(bm64.reshape(-1) == bi)[0] for bi in range(7)]

    pipe = DiffusionPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(dev)
    pipe.set_progress_bar_config(disable=True)
    tr = pipe.transformer
    orig_fwd = tr.forward

    G_sc = np.zeros((10, 50, 50), dtype=np.float64)
    G_f16_x0 = {b: np.zeros((51 * 16, 51 * 16), dtype=np.float64) for b in range(4, 10)}
    sigmas_saved = None

    # Isotropic Jacobian probe steps for Weak-Constraint 4D-Var drift noise R_b
    probe_steps = [0, 2, 5, 10, 15, 20, 25, 30, 35, 40, 44, 47, 49]
    jac_band7 = np.zeros((len(probe_steps), 7), dtype=np.float64)
    j49_num = np.zeros(7, dtype=np.float64)
    j49_den = np.zeros(7, dtype=np.float64)

    for p_idx, (prompt, seed) in enumerate(zip(prompts, seeds)):
        rec_x0_dct = []
        rec_v_dct = []
        cap = {}

        def hook_fwd(
            hidden_states,
            encoder_hidden_states=None,
            pooled_projections=None,
            timestep=None,
            img_ids=None,
            txt_ids=None,
            guidance=None,
            **kw,
        ):
            step = len(rec_v_dct)
            if step == 0:
                u0 = unpack_128(hidden_states.float())
                x0d = torch.matmul(torch.matmul(D128, u0), D128.T)[0].permute(1, 2, 0).reshape(16384, 16)
                rec_x0_dct.append(x0d)
                if p_idx < n_probe:
                    cap["enc"] = encoder_hidden_states.detach()
                    cap["pool"] = pooled_projections.detach()
                    cap["img_ids"] = img_ids.detach()
                    cap["txt_ids"] = txt_ids.detach()
                    cap["guid"] = guidance.detach() if guidance is not None else None

            out = orig_fwd(
                hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                pooled_projections=pooled_projections,
                timestep=timestep,
                img_ids=img_ids,
                txt_ids=txt_ids,
                guidance=guidance,
                **kw,
            )
            v = out[0] if isinstance(out, tuple) else out.sample
            uv = unpack_128(v.float())
            vd = torch.matmul(torch.matmul(D128, uv), D128.T)[0].permute(1, 2, 0).reshape(16384, 16)
            rec_v_dct.append(vd)

            if p_idx < n_probe:
                if step in probe_steps or step in (42, 43):
                    cap[("x", step)] = hidden_states.detach()
                    cap[("v", step)] = v.detach().float()
                    cap[("ts", step)] = timestep.detach()
            return out

        tr.forward = hook_fwd
        gen = torch.Generator(device=dev).manual_seed(seed)
        with torch.no_grad():
            _ = pipe(
                prompt=prompt,
                num_inference_steps=50,
                height=1024,
                width=1024,
                guidance_scale=3.5,
                max_sequence_length=512,
                generator=gen,
            )
        tr.forward = orig_fwd

        sg = pipe.scheduler.sigmas.detach().float().cpu().numpy()
        if sigmas_saved is None:
            sigmas_saved = sg.copy()

        # 1. Accumulate unpacked 128x128 10-band Grams (scalar + 16x16 cross-channel + x_0 co-kriging)
        Vd = torch.stack(rec_v_dct, dim=0)  # [50, 16384, 16]
        X0d = rec_x0_dct[0].unsqueeze(0)    # [1, 16384, 16]
        for b in range(10):
            mt = masks10_t[b]
            m_b = int(mt.numel())
            yb = Vd[:, mt, :]
            yf = yb.reshape(50, -1)
            G_sc[b] += ((yf @ yf.T) / float(yf.shape[1])).double().cpu().numpy()
            if b >= 4:
                x0b = X0d[:, mt, :]
                Zx = torch.cat([x0b, yb], dim=0).permute(0, 2, 1).reshape(51 * 16, m_b)
                G_f16_x0[b] += ((Zx @ Zx.T) / float(m_b)).double().cpu().numpy()

        # 2. Jacobian probes on the first n_probe calibration prompts
        if p_idx < n_probe:
            with torch.no_grad():
                # 2a. Isotropic 7-band finite-difference sensitivity across probe_steps
                for si, step in enumerate(probe_steps):
                    x_s = cap[("x", step)]
                    v_s = cap[("v", step)]
                    eps_mag = 0.02 * x_s.float().std().item()
                    g_p = torch.Generator(device=dev).manual_seed(777 + p_idx * 100 + step)
                    dx = torch.randn(x_s.shape, generator=g_p, device=dev, dtype=torch.float32) * eps_mag
                    v_pert = orig_fwd(
                        (x_s.float() + dx).to(x_s.dtype),
                        encoder_hidden_states=cap["enc"],
                        pooled_projections=cap["pool"],
                        timestep=cap[("ts", step)],
                        img_ids=cap["img_ids"],
                        txt_ids=cap["txt_ids"],
                        guidance=cap["guid"],
                        return_dict=False,
                    )[0].float()
                    dv = v_pert - v_s

                    dx_g = dx[0].reshape(64, 64, 64).permute(2, 0, 1)
                    dv_g = dv[0].reshape(64, 64, 64).permute(2, 0, 1)
                    dx_d = (D64 @ dx_g @ D64.T).reshape(64, -1)
                    dv_d = (D64 @ dv_g @ D64.T).reshape(64, -1)
                    for bi in range(7):
                        m = masks64_t[bi]
                        num = (dv_d[:, m] * dx_d[:, m]).sum().double().item()
                        den = (dx_d[:, m] ** 2).sum().double().item()
                        jac_band7[si, bi] += num / (den + 1e-12)

                # 2b. On-manifold step-49 7-band directional Jacobian along realistic 6-step causal drift (43 -> 49)
                x_43 = cap[("x", 43)].float()
                v_43 = cap[("v", 43)]
                v_42 = cap[("v", 42)]
                x_pred = x_43 + (sg[44] - sg[43]) * v_43
                for j in range(44, 49):
                    al = 6.0 * (1.0 - math.exp(-(j - 43) / 6.0))
                    vj = v_43 + al * (v_43 - v_42)
                    x_pred = x_pred + (sg[j + 1] - sg[j]) * vj
                dx49 = x_pred - cap[("x", 49)].float()
                v49_pert = orig_fwd(
                    x_pred.to(torch.bfloat16),
                    encoder_hidden_states=cap["enc"],
                    pooled_projections=cap["pool"],
                    timestep=cap[("ts", 49)],
                    img_ids=cap["img_ids"],
                    txt_ids=cap["txt_ids"],
                    guidance=cap["guid"],
                    return_dict=False,
                )[0].float()
                dv49 = v49_pert - cap[("v", 49)]
                dx49_d = (D64 @ dx49[0].reshape(64, 64, 64).permute(2, 0, 1) @ D64.T).reshape(64, -1)
                dv49_d = (D64 @ dv49[0].reshape(64, 64, 64).permute(2, 0, 1) @ D64.T).reshape(64, -1)
                for bi in range(7):
                    m = masks64_t[bi]
                    j49_num[bi] += (dv49_d[:, m] * dx49_d[:, m]).sum().double().item()
                    j49_den[bi] += (dx49_d[:, m] ** 2).sum().double().item()

        del Vd, X0d, rec_x0_dct, rec_v_dct, cap
        torch.cuda.empty_cache()
        print(f"  [{p_idx + 1:2d}/{n_tr}] calibrated ({time.perf_counter() - t0:.1f}s)", flush=True)

    G_sc /= float(n_tr)
    for b in range(4, 10):
        G_f16_x0[b] /= float(n_tr)
    jac_band7 /= float(n_probe)
    J_b49_64 = j49_num / (j49_den + 1e-12)

    # Interpolate isotropic Jacobian sensitivity to [50, 10] unpacked radial bands
    a_c = np.arange(128, dtype=np.float64)[:, None] / 128.0
    b_c = np.arange(128, dtype=np.float64)[None, :] / 128.0
    r128 = (np.sqrt(a_c ** 2 + b_c ** 2) / math.sqrt(2.0)).reshape(-1)
    J_band7_50 = np.stack([np.interp(np.arange(50), probe_steps, jac_band7[:, bi]) for bi in range(7)], axis=1)
    r_edges7 = np.array(BAND_EDGES_64, dtype=np.float64)
    r_mid7 = 0.5 * (r_edges7[:-1] + r_edges7[1:])
    J_norm_10 = np.zeros((50, 10), dtype=np.float64)
    for b in range(10):
        r_eq = min(2.0 * float(np.mean(r128[masks10_np[b]])), 1.0)
        for t in range(50):
            J_norm_10[t, b] = np.interp(r_eq, r_mid7, J_band7_50[t])

    bundle = {
        "edges10": torch.from_numpy(BAND_EDGES_128.astype(np.float64)),
        "sigmas": torch.from_numpy(sigmas_saved.astype(np.float64)),
        "G_sc": torch.from_numpy(G_sc.astype(np.float32)),
        "G_f16_x0": {b: torch.from_numpy(G_f16_x0[b].astype(np.float32)) for b in range(4, 10)},
        "J_norm_10": torch.from_numpy(J_norm_10.astype(np.float64)),
        "J_b49_64": torch.from_numpy(J_b49_64.astype(np.float64)),
        "meta": f"KalSea-v2 (4D-SCMOGP) FLUX.1-dev calibration ({n_tr} disjoint prompts, {n_probe} Jacobian probes)",
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(bundle, args.out)
    print(f"J_b49_64 = {np.round(J_b49_64, 2)}")
    print(f"Saved {args.out} ({os.path.getsize(args.out) / 1e6:.2f} MB) in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
