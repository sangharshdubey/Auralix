"""Gardner (1995) non-uniform partitioned FFT convolution.

Reference:
    W. G. Gardner, "Efficient Convolution without Input-Output Delay",
    Journal of the Audio Engineering Society, Vol. 43, No. 3, 1995.

Splits an impulse response into geometrically growing partitions:
  - Early partition(s): small FFT blocks (e.g. 256 samples) for crisp, low-latency response.
  - Late tail partitions: progressively larger FFT blocks (512, 1024, 2048, 4096) for
    minimal CPU overhead on long room reverberation tails.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve


def build_gardner_partitions(ir_length: int, base_block: int = 256) -> list[tuple[int, int]]:
    """Return ``(start_idx, length)`` slices using Gardner's doubling schedule."""
    if ir_length <= 0:
        return []
    partitions: list[tuple[int, int]] = []
    pos = 0
    size = max(64, int(base_block))
    max_size = 8192
    # Two partitions of each size (classic Gardner 1, 1, 2, 2, 4, 4, ... schedule)
    repeat_count = 0
    while pos < ir_length:
        end = min(pos + size, ir_length)
        partitions.append((pos, end - pos))
        pos = end
        repeat_count += 1
        if repeat_count >= 2 and size < max_size:
            size *= 2
            repeat_count = 0
    return partitions


def non_uniform_partitioned_convolve(
    signal: np.ndarray,
    ir: np.ndarray,
    base_block: int = 256,
) -> np.ndarray:
    """Convolve 1D ``signal`` with 1D ``ir`` using Gardner non-uniform partitions.

    Math in plain language:
        Because linear convolution is linear in both the signal and the filter,
        splitting the impulse response into disjoint segments h = sum_p h_p
        means:
            x * h = sum_p (x * h_p shifted by start_p)
        Each short early segment runs fast with low delay, while long reverb
        tails use large FFT blocks to cut per-sample FFT overhead dramatically.
    """
    x = np.asarray(signal, dtype=np.float64)
    h = np.asarray(ir, dtype=np.float64)
    if x.size == 0 or h.size == 0:
        return np.zeros(0, dtype=np.float64)

    out_len = len(x) + len(h) - 1
    out = np.zeros(out_len, dtype=np.float64)
    partitions = build_gardner_partitions(len(h), base_block=base_block)

    for start, length in partitions:
        h_part = h[start : start + length]
        # Process signal in blocks matched to this partition's size
        block_size = max(length, base_block)
        for s_idx in range(0, len(x), block_size):
            x_block = x[s_idx : s_idx + block_size]
            conv = fftconvolve(x_block, h_part, mode="full")
            dst_start = s_idx + start
            out[dst_start : dst_start + len(conv)] += conv

    return out
