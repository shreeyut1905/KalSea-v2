"""KalSea-v2 (4D-SCMOGP): 4D-Var Spectral-Channel Multi-Output GP Caching for FLUX.1-dev."""
from .cache import DEFAULT_CALIB_PATH, DEFAULT_J_B49_64, SCHEDULES, KalSeaV2Cache, KalSeaV2Engine
from .spectral import BAND_EDGES_64, BAND_EDGES_128, dct_matrix, make_128_band_masks, pack_64, unpack_128

__all__ = [
    "KalSeaV2Engine",
    "KalSeaV2Cache",
    "SCHEDULES",
    "DEFAULT_CALIB_PATH",
    "DEFAULT_J_B49_64",
    "BAND_EDGES_64",
    "BAND_EDGES_128",
    "dct_matrix",
    "make_128_band_masks",
    "unpack_128",
    "pack_64",
]
