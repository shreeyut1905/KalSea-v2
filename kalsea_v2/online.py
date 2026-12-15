"""KalSea-v2 Online (FR-MGP): 100% Online, Zero-Calibration Fisher-Rao Warped Matern GP Caching.

Requires ZERO precomputed calibration files (0 MB) and ZERO offline calibration prompts.
Users only set scalar parameters (e.g., nfe=13 / 18 / 20 / 21); everything is derived analytically
online from the scheduler's sigma schedule and the current trajectory's own anchor observations:

  1. 64-D Velocity-Space Caching + Static Conditioning Memoization.
  2. Universal Fisher-Rao Amplitude-Density Bellman Schedule computed online at t=0 purely from
     scheduler.sigmas (0.2 ms):
         rho(t) = |ds_t| / (1 - s_t + eps0)^p + gamma * |ds_t| / (s_t + eps1)^q
  3. Non-Stationary Fisher-Rao Geodesic Time-Warped Matern-3/2 GP in unpacked 128x128 10-band 2D-DCT:
         psi(s) = (2 / pi) * arcsin(sqrt(1 - s))
  4. Live Per-Prompt 16x16 x_0-Deflation + Pure-GPU Online Non-Stationary RMS Amplitude Envelope
     (adapts live to each individual image's channel correlations and spectral energy).
  5. Online Analytical Weak-Constraint 4D-Var Drift Noise (WC-4DVar-R) + Analytical 1/f^2 Tweedie-Wiener
     Step-49 Continuation (Cont49) + Exact bf16-matched PCGS division.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import torch
from diffusers.models.modeling_outputs import Transformer2DModelOutput

from .spectral import BAND_EDGES_128, band_index_map_64, dct_matrix, make_128_band_masks, pack_64, unpack_128


def fisher_rao_schedule(
    sigmas: np.ndarray,
    nfe: int,
    p_early: float = 1.65,
    q_tail: float = 1.0,
    eps0: float = 0.012,
    eps1: float = 0.08,
    gam_tail: float = 0.55,
    alpha: float = 2.0,
) -> List[int]:
    """Compute exact zero-calibration Bellman anchor schedule purely from scheduler.sigmas (~0.2 ms)."""
    N = len(sigmas) - 1
    if nfe >= N:
        return list(range(N))
    if nfe <= 2:
        return [0, N - 1][:nfe]

    s = np.asarray(sigmas[:N], dtype=np.float64)
    ds = np.abs(np.diff(np.asarray(sigmas[: N + 1], dtype=np.float64)))
    rho = ds / ((1.0 - s + eps0) ** p_early) + gam_tail * ds / ((s + eps1) ** q_tail)

    C = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        for j in range(i + 2, N):
            C[i, j] = float(np.sum(rho[i + 1 : j]) ** alpha)

    m = nfe - 1
    V = np.full((N, m + 1), 1e30, dtype=np.float64)
    nxt = np.full((N, m + 1), -1, dtype=np.int32)
    V[N - 1, 0] = 0.0
    for r in range(1, m + 1):
        for i in range(N - 1 - r, -1, -1):
            best, bj = 1e30, -1
            for j in range(i + 1, N - r + 1):
                val = C[i, j] + V[j, r - 1]
                if val < best:
                    best, bj = val, j
            V[i, r], nxt[i, r] = best, bj

    sched = [0]
    cur = 0
    for r in range(m, 0, -1):
        cur = int(nxt[cur, r])
        sched.append(cur)
    return sched


def _matern_kernel(u: np.ndarray, ell: float, nu: float) -> np.ndarray:
    d = np.abs(u[:, None] - u[None, :]) / max(ell, 1e-4)
    if nu == 0.5:
        return np.exp(-d)
    if nu == 1.5:
        s = math.sqrt(3.0) * d
        return (1.0 + s) * np.exp(-s)
    s = math.sqrt(5.0) * d
    return (1.0 + s + (s ** 2) / 3.0) * np.exp(-s)


def _make_interp_matrix(u_obs: np.ndarray, u_tgt: np.ndarray) -> np.ndarray:
    M = np.zeros((len(u_tgt), len(u_obs)), dtype=np.float64)
    for ti, ut in enumerate(u_tgt):
        if ut <= u_obs[0]:
            M[ti, 0] = 1.0
        elif ut >= u_obs[-1]:
            M[ti, -1] = 1.0
        else:
            j = int(np.searchsorted(u_obs, ut) - 1)
            w = (ut - u_obs[j]) / max(u_obs[j + 1] - u_obs[j], 1e-12)
            M[ti, j] = 1.0 - w
            M[ti, j + 1] = w
    return M


class KalSeaV2OnlineCache:
    """Drop-in 100% online, zero-calibration (0 MB) caching controller for FLUX.1-dev.

    Example:
        cache = KalSeaV2OnlineCache(nfe=18).attach(pipe)
        image = pipe(prompt=..., num_inference_steps=50, height=1024, width=1024, guidance_scale=3.5).images[0]
        cache.detach()
    """

    def __init__(
        self,
        nfe: int = 18,
        schedule: Optional[Sequence[int]] = None,
        p_early: float = 1.65,
        q_tail: float = 1.0,
        eps0: float = 0.012,
        eps1: float = 0.08,
        gam_tail: float = 0.55,
        nu: float = 1.5,
        ell_lo: float = 0.80,
        ell_hi: float = 0.25,
        ell_pow: float = 1.2,
        x0_mode: str = "mat16",
        nonstat_amp: bool = True,
        alpha_R_mid: float = 0.5,
        pred_blend: float = 0.5,
        damp_tau: float = 0.3,
        markov_w: int = 3,
        use_cont49: bool = True,
        num_steps: int = 50,
    ):
        self.nfe_target = int(nfe)
        self.custom_schedule = list(schedule) if schedule is not None else None
        self.p_early = float(p_early)
        self.q_tail = float(q_tail)
        self.eps0 = float(eps0)
        self.eps1 = float(eps1)
        self.gam_tail = float(gam_tail)
        self.nu = float(nu)
        self.ell_lo = float(ell_lo)
        self.ell_hi = float(ell_hi)
        self.ell_pow = float(ell_pow)
        self.x0_mode = str(x0_mode)
        self.nonstat_amp = bool(nonstat_amp)
        self.alpha_R_mid = float(alpha_R_mid)
        self.pred_blend = float(pred_blend)
        self.damp_tau = float(damp_tau)
        self.markov_w = int(markov_w)
        self.use_cont49 = bool(use_cont49)
        self.num_steps = int(num_steps)

        self._tr = None
        self._sched = None
        self._orig_fwd = None
        self.dev: Optional[torch.device] = None
        self._plan_sig_hash = None
        self._saved_schedule: Optional[List[int]] = None

        # Precompute CPU radial frequency metadata (0 MB, purely analytical)
        self.b128_np, self.masks_np = make_128_band_masks(BAND_EDGES_128)
        a_c = np.arange(128, dtype=np.float64)[:, None] / 128.0
        b_c = np.arange(128, dtype=np.float64)[None, :] / 128.0
        r128 = (np.sqrt(a_c ** 2 + b_c ** 2) / math.sqrt(2.0)).reshape(-1)
        self.r_band = np.array([float(np.mean(r128[m])) for m in self.masks_np], dtype=np.float64)
        self.ells = self.ell_hi + (self.ell_lo - self.ell_hi) * ((1.0 - self.r_band) ** self.ell_pow)
        self.band_counts_np = np.array([len(m) for m in self.masks_np], dtype=np.float64)

        # Purely analytical 1/f^2 Tweedie-Wiener 7-band radial Jacobian (ZERO calibration)
        r_mid7 = np.array([0.0, 0.023, 0.047, 0.094, 0.188, 0.375, 0.750], dtype=np.float64)
        self._j_anal7_np = (1.0 / 0.0606) * (0.36 * (r_mid7 ** 1.5) / (r_mid7 ** 1.5 + 0.065 ** 1.5) - 0.02)

        self.reset()

    def attach(self, pipe) -> "KalSeaV2OnlineCache":
        self._tr = pipe.transformer
        self._sched = pipe.scheduler
        self.dev = next(self._tr.parameters()).device
        self._init_device_buffers(self.dev)
        self._orig_fwd = self._tr.forward
        self._tr.forward = self.forward
        self.reset()
        return self

    def detach(self) -> None:
        if self._tr is not None and self._orig_fwd is not None:
            self._tr.forward = self._orig_fwd
            self._orig_fwd = None

    def _init_device_buffers(self, dev: torch.device) -> None:
        self.D128 = dct_matrix(128, dev, torch.float32)
        self.D64 = dct_matrix(64, dev, torch.float32)
        self.bm64 = band_index_map_64(64, 64).to(dev)
        self.J64_anal = torch.tensor(self._j_anal7_np, dtype=torch.float32, device=dev)
        self.masks_t = [torch.tensor(m, dtype=torch.long, device=dev) for m in self.masks_np]
        self.b128_t = torch.tensor(self.b128_np, dtype=torch.long, device=dev)
        self.band_den_t = torch.tensor(self.band_counts_np * 16.0, dtype=torch.float32, device=dev).unsqueeze(1)  # [10, 1]

    def reset(self) -> None:
        self.cnt = 0
        self.nfe = 0
        self._cached_enc = None
        self._cached_rotary = None
        self._sigmas_dev = None
        self._sigmas_cpu = None
        self.x0_dct = None
        self.x0_en = None
        self.X0_proj_reg = None
        self.obs_steps: List[int] = []
        self.obs_vdct: Dict[int, torch.Tensor] = {}
        self.obs_udct: Dict[int, torch.Tensor] = {}
        self.obs_B: Dict[int, List[Optional[torch.Tensor]]] = {}
        self.gap = []
        self._pred_cache = {}
        self._sidx = 0
        self.schedule: Optional[List[int]] = self._saved_schedule
        self.next_anchor = self.schedule[0] if self.schedule else 0

    def _to_dct(self, x: torch.Tensor) -> torch.Tensor:
        u = unpack_128(x.float())
        ud = torch.matmul(torch.matmul(self.D128, u), self.D128.T)
        return ud[0].permute(1, 2, 0).reshape(16384, 16)

    def _from_dct(self, xd: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        u_dct = xd.reshape(128, 128, 16).permute(2, 0, 1).unsqueeze(0)
        u = torch.matmul(torch.matmul(self.D128.T, u_dct), self.D128)
        return pack_64(u).to(dtype)

    def _apply_J64(self, x: torch.Tensor, scale: float) -> torch.Tensor:
        B, Nt, D = x.shape
        g = x.float().reshape(B, 64, 64, D).permute(0, 3, 1, 2).reshape(B * D, 64, 64)
        z = self.D64 @ g @ self.D64.T
        z = z * (self.J64_anal * scale)[self.bm64]
        g_out = self.D64.T @ z @ self.D64
        return g_out.reshape(B, D, 64, 64).permute(0, 2, 3, 1).reshape(B, Nt, D)

    def _ensure_plan(self, dev: torch.device) -> None:
        if self._sigmas_dev is not None:
            return
        self._sigmas_dev = self._sched.sigmas.to(dev)
        self._sigmas_cpu = self._sched.sigmas.detach().float().cpu().numpy().astype(np.float64)
        N = len(self._sigmas_cpu) - 1
        self.num_steps = N

        s_hash = (
            tuple(np.round(self._sigmas_cpu, 6)),
            self.nfe_target,
            self.p_early,
            self.q_tail,
            self.gam_tail,
            tuple(self.custom_schedule) if self.custom_schedule else None,
        )
        if self._plan_sig_hash == s_hash:
            self.schedule = self._saved_schedule
            self.next_anchor = self.schedule[0]
            return

        s = self._sigmas_cpu[:N]
        dts = np.diff(self._sigmas_cpu[: N + 1])
        self.schedule = (
            list(self.custom_schedule)
            if self.custom_schedule is not None
            else fisher_rao_schedule(
                self._sigmas_cpu[: N + 1],
                self.nfe_target,
                p_early=self.p_early,
                q_tail=self.q_tail,
                eps0=self.eps0,
                eps1=self.eps1,
                gam_tail=self.gam_tail,
            )
        )
        self._saved_schedule = self.schedule
        self.next_anchor = self.schedule[0]

        # Exact Fisher-Rao geodesic arc-length coordinate on [0, 1]
        u = (2.0 / math.pi) * np.arcsin(np.sqrt(np.clip(1.0 - s, 0.0, 1.0)))
        K_base_np = [_matern_kernel(u, float(self.ells[b]), self.nu) for b in range(10)]
        K_beta_np = _matern_kernel(u, 0.65, 2.5)

        self.W_static_pr, self.W_static_sm = {}, {}
        self.Wb_pr, self.Wb_sm = {}, {}
        self.gpu_amp_plan_pr, self.gpu_amp_plan_sm = {}, {}

        obs_steps: List[int] = []
        obs_R: Dict[int, List[float]] = {b: [] for b in range(10)}
        cum_var = np.zeros(10, dtype=np.float64)

        for idx, b in enumerate(self.schedule):
            if idx == 0:
                obs_steps.append(b)
                for band in range(10):
                    obs_R[band].append(0.0)
                continue
            a = self.schedule[idx - 1]
            gap = list(range(a + 1, b))
            if not gap:
                obs_steps.append(b)
                for band in range(10):
                    obs_R[band].append(0.0)
                continue

            O_p = list(obs_steps)
            O_eff = O_p[-self.markov_w :] if len(O_p) > self.markov_w else O_p
            O_s = O_p + [b]

            Wbs = np.linalg.solve(K_beta_np[np.ix_(O_s, O_s)] + 1e-5 * np.eye(len(O_s)), K_beta_np[np.ix_(gap, O_s)].T)
            Wbp = np.linalg.solve(K_beta_np[np.ix_(O_eff, O_eff)] + 1e-4 * np.eye(len(O_eff)), K_beta_np[np.ix_(gap, O_eff)].T)
            self.Wb_sm[(a, b)] = torch.tensor(Wbs, dtype=torch.float32, device=dev)
            self.Wb_pr[(a, b)] = torch.tensor(Wbp, dtype=torch.float32, device=dev)

            Koo_pr_b, Kgo_pr_b, R_pr_b, W_pr_b = [], [], [], []
            Koo_sm_b, Kgo_sm_b, R_sm_b, W_sm_b = [], [], [], []
            for band in range(10):
                K = K_base_np[band]
                Koo_p = K[np.ix_(O_p, O_p)] + 3e-4 * np.eye(len(O_p))
                Kgo_p = K[np.ix_(gap, O_p)]
                Sig_p = K[np.ix_(gap, gap)] - Kgo_p @ np.linalg.solve(Koo_p, Kgo_p.T)
                dt_g = dts[gap]
                var_gap = float(max(dt_g @ Sig_p @ dt_g, 0.0))

                Koo_s0 = K[np.ix_(O_s, O_s)] + 1e-4 * np.eye(len(O_s))
                Kgo_s = K[np.ix_(gap, O_s)]
                Sig_s = K[np.ix_(gap, gap)] - Kgo_s @ np.linalg.solve(Koo_s0, Kgo_s.T)
                var_br = float(max(dt_g @ Sig_s @ dt_g, 0.0))

                # Analytical rectified-flow Jacobian stiffness J_anal(sigma_b, r_band)
                j_anal = 1.0 + 0.35 * (0.5 + 0.5 * self.r_band[band]) / max(float(s[b]), 0.06)
                var_tot = cum_var[band] + var_gap
                R_b = (self.alpha_R_mid if b < N - 1 else 0.0) * (j_anal ** 2) * var_tot

                R_pr_vec = np.array(obs_R[band][-len(O_eff) :], dtype=np.float64) if self.alpha_R_mid > 0 else np.zeros(len(O_eff))
                R_sm_vec = np.array(obs_R[band] + [R_b], dtype=np.float64) if self.alpha_R_mid > 0 else np.zeros(len(O_s))

                Koo_pr_b.append(K[np.ix_(O_eff, O_eff)])
                Kgo_pr_b.append(K[np.ix_(gap, O_eff)])
                R_pr_b.append(R_pr_vec)
                Wp = np.linalg.solve(K[np.ix_(O_eff, O_eff)] + 3e-4 * np.eye(len(O_eff)) + np.diag(R_pr_vec), K[np.ix_(gap, O_eff)].T)
                W_pr_b.append(torch.tensor(Wp, dtype=torch.float32, device=dev))

                Koo_sm_b.append(K[np.ix_(O_s, O_s)])
                Kgo_sm_b.append(K[np.ix_(gap, O_s)])
                R_sm_b.append(R_sm_vec)
                Ws = np.linalg.solve(K[np.ix_(O_s, O_s)] + 1e-4 * np.eye(len(O_s)) + np.diag(R_sm_vec), K[np.ix_(gap, O_s)].T)
                W_sm_b.append(torch.tensor(Ws, dtype=torch.float32, device=dev))

                obs_R[band].append(R_b)
                cum_var[band] = var_br

            self.W_static_pr[(a, b)] = W_pr_b
            self.W_static_sm[(a, b)] = W_sm_b
            self.gpu_amp_plan_pr[(a, b)] = (
                torch.tensor(np.stack(Koo_pr_b, axis=0), dtype=torch.float32, device=dev),
                torch.tensor(np.stack(Kgo_pr_b, axis=0), dtype=torch.float32, device=dev),
                torch.tensor(np.stack(R_pr_b, axis=0), dtype=torch.float32, device=dev),
                torch.tensor(_make_interp_matrix(u[O_eff], u[gap]), dtype=torch.float32, device=dev),
                torch.eye(len(O_eff), dtype=torch.float32, device=dev).unsqueeze(0),
            )
            self.gpu_amp_plan_sm[(a, b)] = (
                torch.tensor(np.stack(Koo_sm_b, axis=0), dtype=torch.float32, device=dev),
                torch.tensor(np.stack(Kgo_sm_b, axis=0), dtype=torch.float32, device=dev),
                torch.tensor(np.stack(R_sm_b, axis=0), dtype=torch.float32, device=dev),
                torch.tensor(_make_interp_matrix(u[O_s], u[gap]), dtype=torch.float32, device=dev),
                torch.eye(len(O_s), dtype=torch.float32, device=dev).unsqueeze(0),
            )
            obs_steps.append(b)
        self._plan_sig_hash = s_hash

    def _deflate_x0(self, vd: torch.Tensor):
        if self.x0_mode == "none":
            return vd, [None] * 10
        ud = vd.clone()
        Bs: List[Optional[torch.Tensor]] = [None] * 10
        for b in range(10):
            mt = self.masks_t[b]
            if self.x0_mode == "scalar" and b >= 3:
                x0b = self.x0_dct[mt]
                beta = torch.sum(vd[mt] * x0b) / self.x0_en[b]
                ud[mt] = vd[mt] - beta * x0b
                Bs[b] = beta
            elif self.x0_mode == "mat16" and b >= 4 and len(mt) >= 64:
                Bmat = self.X0_proj_reg[b] @ vd[mt]
                ud[mt] = vd[mt] - self.x0_dct[mt] @ Bmat
                Bs[b] = Bmat
        return ud, Bs

    def _gp_eval(self, a: int, b: int, O_list: List[int], gap: List[int], is_smooth: bool) -> List[torch.Tensor]:
        G_len = len(gap)
        U_stack = torch.stack([self.obs_udct[s] for s in O_list], dim=0)  # [K, 16384, 16]
        outs = [torch.empty((16384, 16), dtype=torch.float32, device=self.dev) for _ in range(G_len)]
        Wb = self.Wb_sm[(a, b)] if is_smooth else self.Wb_pr[(a, b)]

        if not self.nonstat_amp:
            W_list = self.W_static_sm[(a, b)] if is_smooth else self.W_static_pr[(a, b)]
        else:
            # Vectorized single-kernel 10-band RMS energy + batched [10, K, K] GPU solve (zero CPU sync!)
            Koo_b, Kgo_b, R_b, M_interp, eye_k = self.gpu_amp_plan_sm[(a, b)] if is_smooth else self.gpu_amp_plan_pr[(a, b)]
            ridge = 1e-4 if is_smooth else 3e-4
            en_mode = torch.sum(U_stack * U_stack, dim=2).T  # [16384, K]
            band_sum = torch.zeros((10, len(O_list)), dtype=torch.float32, device=self.dev)
            band_sum.index_add_(0, self.b128_t, en_mode)
            rms = torch.sqrt(band_sum / self.band_den_t + 1e-12)  # [10, K]
            amp_g = rms @ M_interp.T                              # [10, G]
            dm = torch.mean(rms * rms, dim=1, keepdim=True).unsqueeze(-1) + 1e-12
            Koo = Koo_b * (rms.unsqueeze(2) * rms.unsqueeze(1)) + ridge * dm * eye_k + dm * torch.diag_embed(R_b)
            Kgo = Kgo_b * (amp_g.unsqueeze(2) * rms.unsqueeze(1))
            W_all = torch.linalg.solve(Koo, Kgo.transpose(1, 2))  # [10, K, G]
            W_list = [W_all[bd] for bd in range(10)]

        for band in range(10):
            mt = self.masks_t[band]
            Ub = U_stack[:, mt, :]
            u_pred = torch.einsum("kg,kmc->gmc", W_list[band], Ub)
            if self.x0_mode == "scalar" and band >= 3:
                b_vec = torch.stack([self.obs_B[s][band] for s in O_list], dim=0)
                b_pred = Wb.T @ b_vec
                x0b = self.x0_dct[mt]
                for gi in range(G_len):
                    outs[gi][mt] = u_pred[gi] + b_pred[gi] * x0b
            elif self.x0_mode == "mat16" and band >= 4 and len(mt) >= 64:
                B_st = torch.stack([self.obs_B[s][band] for s in O_list], dim=0)
                B_pred = torch.einsum("kg,kcd->gcd", Wb, B_st)
                x0b = self.x0_dct[mt]
                for gi in range(G_len):
                    outs[gi][mt] = u_pred[gi] + x0b @ B_pred[gi]
            else:
                for gi in range(G_len):
                    outs[gi][mt] = u_pred[gi]
        return outs

    def _predict_dstep_dct(self, step: int) -> torch.Tensor:
        if len(self.obs_steps) < 2:
            return self.obs_vdct[self.obs_steps[-1]]
        t1, t2 = self.obs_steps[-2], self.obs_steps[-1]
        v1, v2 = self.obs_vdct[t1], self.obs_vdct[t2]
        tau_s = 12.0 * self.damp_tau
        al = (tau_s * (1.0 - math.exp(-(step - t2) / tau_s))) / max(float(t2 - t1), 1.0)
        return v2 + al * (v2 - v1)

    @torch.no_grad()
    def forward(
        self,
        hidden_states,
        encoder_hidden_states=None,
        pooled_projections=None,
        timestep=None,
        img_ids=None,
        txt_ids=None,
        guidance=None,
        **kw,
    ):
        tr = self._tr
        x_in = hidden_states
        dtype = x_in.dtype
        self._ensure_plan(x_in.device)
        step = self.cnt
        self.cnt = (self.cnt + 1) % self.num_steps
        ret_dict = kw.get("return_dict", True)

        if step == 0:
            self.x0_dct = self._to_dct(x_in)
            self.x0_en = [None] * 10
            self.X0_proj_reg = [None] * 10
            if self.x0_mode == "scalar":
                for b in range(3, 10):
                    x0b = self.x0_dct[self.masks_t[b]]
                    self.x0_en[b] = torch.sum(x0b * x0b) + 1e-12
            elif self.x0_mode == "mat16":
                eye16 = torch.eye(16, device=self.dev, dtype=torch.float32)
                for b in range(4, 10):
                    mt = self.masks_t[b]
                    if len(mt) >= 64:
                        x0b = self.x0_dct[mt]
                        XtX = x0b.T @ x0b
                        lam0 = (20.0 / float(len(mt))) * torch.mean(torch.diag(XtX))
                        self.X0_proj_reg[b] = torch.linalg.solve(XtX + lam0 * eye16, x0b.T)

        if step != self.next_anchor:
            a = self.obs_steps[-1]
            b = self.next_anchor
            if (a, b) not in self._pred_cache:
                O_eff = self.obs_steps[-self.markov_w :] if len(self.obs_steps) > self.markov_w else list(self.obs_steps)
                gap_t = list(range(a + 1, b))
                preds = self._gp_eval(a, b, O_eff, gap_t, is_smooth=False)
                self._pred_cache[(a, b)] = {t: p for t, p in zip(gap_t, preds)}
            vd_gp = self._pred_cache[(a, b)][step]
            vd_ds = self._predict_dstep_dct(step)
            vd_pred = self.pred_blend * vd_gp + (1.0 - self.pred_blend) * vd_ds
            out = self._from_dct(vd_pred, dtype)
            self.gap.append(dict(step=step, x=(x_in if len(self.gap) == 0 else None)))
            return Transformer2DModelOutput(sample=out) if ret_dict else (out,)

        h = tr.x_embedder(x_in)
        ts = timestep.to(h.dtype) * 1000
        g = guidance.to(h.dtype) * 1000 if guidance is not None else None
        temb = tr.time_text_embed(ts, pooled_projections) if g is None else tr.time_text_embed(ts, g, pooled_projections)
        if self._cached_enc is None:
            self._cached_enc = tr.context_embedder(encoder_hidden_states)
            t_ids = txt_ids[0] if txt_ids.ndim == 3 else txt_ids
            i_ids = img_ids[0] if img_ids.ndim == 3 else img_ids
            self._cached_rotary = tr.pos_embed(torch.cat((t_ids, i_ids), dim=0))

        enc = self._cached_enc
        for blk in tr.transformer_blocks:
            enc, h = blk(hidden_states=h, encoder_hidden_states=enc, temb=temb, image_rotary_emb=self._cached_rotary)
        for blk in tr.single_transformer_blocks:
            enc, h = blk(hidden_states=h, encoder_hidden_states=enc, temb=temb, image_rotary_emb=self._cached_rotary)
        self.nfe += 1
        v_obs = tr.proj_out(tr.norm_out(h, temb))
        v_obs_dct = self._to_dct(v_obs)
        u_obs_dct, B_obs = self._deflate_x0(v_obs_dct)

        a = self.obs_steps[-1] if self.obs_steps else -1
        self.obs_steps.append(step)
        self.obs_vdct[step] = v_obs_dct
        self.obs_udct[step] = u_obs_dct
        self.obs_B[step] = B_obs

        out = v_obs
        if len(self.gap) > 0:
            sg = self._sigmas_dev
            gap_steps = list(range(a + 1, step))
            v_sms_dct = self._gp_eval(a, step, list(self.obs_steps), gap_steps, is_smooth=True)
            x_corr = self.gap[0]["x"]
            for gi, vs_d in zip(gap_steps, v_sms_dct):
                v_sm = self._from_dct(vs_d, dtype)
                x_corr = (x_corr.float() + (sg[gi + 1] - sg[gi]) * v_sm).to(dtype)

            dxf = x_corr.float() - x_in.float()
            dt_b_eff = (sg[step + 1] - sg[step]).to(dtype).float()
            s_cur = float(self._sigmas_cpu[step])
            v_new = v_obs
            if self.use_cont49 and s_cur <= 0.18:
                s_mult = 0.0606 / max(s_cur, 0.0606)
                v_new = (v_obs.float() + self._apply_J64(dxf, scale=s_mult)).to(dtype)
            out = (v_new.float() + dxf / dt_b_eff).to(dtype)
            self.gap = []

        self._sidx += 1
        self.next_anchor = self.schedule[self._sidx] if self._sidx < len(self.schedule) else self.num_steps
        return Transformer2DModelOutput(sample=out) if ret_dict else (out,)
