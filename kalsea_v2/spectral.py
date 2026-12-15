"""Spectral utilities for KalSea-v2: orthonormal 2D-DCT, radial band partitions, and exact FLUX latent unpacking."""
from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np
import torch

BAND_EDGES_64 = [0.0, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0 + 1e-6]
BAND_EDGES_128 = np.array([0.0, 0.012, 0.028, 0.06, 0.12, 0.22, 0.35, 0.50, 0.68, 1.0 + 1e-6], dtype=np.float64)


def dct_matrix(n: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """Orthonormal DCT-II matrix D (n x n); Z = D @ X."""
    k = torch.arange(n, dtype=torch.float64).unsqueeze(1)
    i = torch.arange(n, dtype=torch.float64).unsqueeze(0)
    D = torch.cos(math.pi * (2 * i + 1) * k / (2 * n)) * math.sqrt(2.0 / n)
    D[0] = D[0] / math.sqrt(2.0)
    return D.to(device=device, dtype=dtype)


def band_index_map_64(H: int = 64, W: int = 64, edges=BAND_EDGES_64) -> torch.Tensor:
    """7-band radial partition on packed (H, W) DCT grid."""
    a = torch.arange(H, dtype=torch.float64).view(-1, 1) / H
    b = torch.arange(W, dtype=torch.float64).view(1, -1) / W
    r = torch.sqrt(a ** 2 + b ** 2) / math.sqrt(2.0)
    return torch.bucketize(r, torch.tensor(edges[1:-1], dtype=torch.float64), right=True).long()


def make_128_band_masks(edges10: np.ndarray = BAND_EDGES_128) -> Tuple[np.ndarray, List[np.ndarray]]:
    """10-band radial partition on unpacked 128x128 VAE latent DCT grid."""
    a_c = np.arange(128, dtype=np.float64)[:, None] / 128.0
    b_c = np.arange(128, dtype=np.float64)[None, :] / 128.0
    r128 = (np.sqrt(a_c ** 2 + b_c ** 2) / math.sqrt(2.0)).reshape(-1)
    b128 = np.zeros(len(r128), dtype=np.int64)
    pos = r128 > 0
    b128[pos] = np.clip(np.digitize(r128[pos], edges10[1:-1], right=True) + 1, 1, 9)
    masks = [np.where(b128 == b)[0] for b in range(10)]
    return b128, masks


def unpack_128(x: torch.Tensor) -> torch.Tensor:
    """Unpack FLUX packed latent tokens [B, 4096, 64] -> native VAE grid [B, 16, 128, 128]."""
    B = x.shape[0]
    return x.reshape(B, 64, 64, 16, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(B, 16, 128, 128)


def pack_64(u: torch.Tensor) -> torch.Tensor:
    """Inverse of unpack_128: [B, 16, 128, 128] -> [B, 4096, 64]."""
    B = u.shape[0]
    return u.reshape(B, 16, 64, 2, 64, 2).permute(0, 2, 4, 1, 3, 5).reshape(B, 4096, 64)
