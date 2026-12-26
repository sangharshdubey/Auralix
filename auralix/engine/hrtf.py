"""SOFA HRTF loader and spatial HRIR lookup / interpolation.

Reads standard SOFA ``SimpleFreeFieldHRIR`` files (such as MIT KEMAR) using
``sofar``. Each measurement position stores a stereo pair of Head-Related
Impulse Responses (HRIRs): ``hrir_left[n]`` and ``hrir_right[n]``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
from scipy.spatial import cKDTree

from auralix.engine.coords import sofa_spherical_to_unit_vectors, spherical_to_unit_vector


@dataclass
class HrtfDataset:
    """Loaded HRTF dataset with KD-tree spatial indexing on the unit sphere."""

    name: str
    sample_rate: int
    azimuths_deg: np.ndarray      # shape (M,)
    elevations_deg: np.ndarray    # shape (M,)
    ir_left: np.ndarray           # shape (M, N), float64
    ir_right: np.ndarray          # shape (M, N), float64
    source_path: Path | None = None

    def __post_init__(self) -> None:
        self.ir_left = np.asarray(self.ir_left, dtype=np.float64)
        self.ir_right = np.asarray(self.ir_right, dtype=np.float64)
        self.azimuths_deg = np.asarray(self.azimuths_deg, dtype=np.float64)
        self.elevations_deg = np.asarray(self.elevations_deg, dtype=np.float64)

        if self.ir_left.shape != self.ir_right.shape:
            raise ValueError("Left and right HRIR arrays must have matching shapes.")

        # Convert every measurement angle to a 3D unit vector on the sphere so
        # nearest-neighbor distances are true chord distances (no ±180° wrap bug).
        self._unit_vectors = sofa_spherical_to_unit_vectors(self.azimuths_deg, self.elevations_deg)
        self._kdtree = cKDTree(self._unit_vectors)

    @property
    def num_positions(self) -> int:
        return int(self.ir_left.shape[0])

    @property
    def num_taps(self) -> int:
        return int(self.ir_left.shape[1])

    def lookup(
        self,
        azimuth_deg: float,
        elevation_deg: float,
        method: str = "idw",
        k: int = 4,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return an HRIR pair (left, right) for the requested direction.

        Methods:
            - ``"nearest"``: pick the single closest measured HRIR pair.
            - ``"idw"``: Inverse-Distance Weighted blend of the ``k`` closest
              HRIR pairs on the unit sphere:
                  w_i = 1 / (d_i^2 + eps)
                  w_i = w_i / sum(w)
                  hrir = sum(w_i * hrir_i)
              If the target matches a measurement almost exactly (d_0 < 1e-6),
              return that exact HRIR without smearing.
        """
        target = spherical_to_unit_vector(azimuth_deg, elevation_deg)
        if method == "nearest" or self.num_positions == 1:
            _, idx = self._kdtree.query(target, k=1)
            i = int(idx)
            return self.ir_left[i].copy(), self.ir_right[i].copy()

        neighbors = max(1, min(k, self.num_positions))
        dists, indices = self._kdtree.query(target, k=neighbors)
        dists = np.atleast_1d(np.asarray(dists, dtype=np.float64))
        indices = np.atleast_1d(np.asarray(indices, dtype=np.int64))

        if dists[0] < 1e-6:
            i = int(indices[0])
            return self.ir_left[i].copy(), self.ir_right[i].copy()

        weights = 1.0 / (dists * dists + 1e-6)
        weights /= np.sum(weights)

        left = np.tensordot(weights, self.ir_left[indices], axes=(0, 0))
        right = np.tensordot(weights, self.ir_right[indices], axes=(0, 0))
        return left.astype(np.float64), right.astype(np.float64)

    def resample(self, target_sr: int) -> "HrtfDataset":
        """Return a copy of the dataset resampled to ``target_sr`` Hz."""
        target_sr = int(target_sr)
        if target_sr == self.sample_rate:
            return self

        factor = gcd(self.sample_rate, target_sr)
        up = target_sr // factor
        down = self.sample_rate // factor
        left_rs = resample_poly(self.ir_left, up, down, axis=-1)
        right_rs = resample_poly(self.ir_right, up, down, axis=-1)
        return HrtfDataset(
            name=self.name,
            sample_rate=target_sr,
            azimuths_deg=self.azimuths_deg.copy(),
            elevations_deg=self.elevations_deg.copy(),
            ir_left=left_rs,
            ir_right=right_rs,
            source_path=self.source_path,
        )


def apply_diffuse_field_eq(
    ir_left: np.ndarray,
    ir_right: np.ndarray,
    sample_rate: int,
    high_shelf_db: float = 0.0,
    high_shelf_hz: float = 5500.0,
    max_boost_db: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Flatten the direction-averaged HRTF frequency response (diffuse-field EQ).

    Math in plain language:
        Every mannequin HRTF (including MIT KEMAR) has an overall tonal color
        shared across all directions — typically extra bass/low-mid bump and a
        dip/notch in the presence and upper-treble region. When you convolve
        multiple stems with raw HRIRs, that shared color makes the whole song
        sound duller than the original stereo mix.

        Diffuse-field equalization removes that shared coloration while keeping
        all directional cues (ITD, ILD, and relative pinna notches) intact:
          1. Average the power spectrum across all M positions and both ears:
                 H_df(f) = sqrt( mean_{m, ear}( |H_{m,ear}(f)|^2 ) )
          2. Gently smooth H_df(f) in frequency so sharp notches don't cause
             ringing or unnatural boosts.
          3. Build one zero-phase inverse EQ curve:
                 G(f) = clamp( H_ref / H_df(f), -12 dB, +max_boost_db )
             where H_ref is the median level in the neutral midrange (500-2000 Hz).
          4. Optionally apply a light high-shelf tilt above ``high_shelf_hz``
             for extra air if desired.
          5. Multiply every HRIR's FFT by the exact same G(f) and invert back
             to time domain.
    """
    n_taps = ir_left.shape[1]
    n_fft = max(1024, 1 << int(np.ceil(np.log2(n_taps * 2))))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))

    spec_l = np.fft.rfft(ir_left, n=n_fft, axis=-1)
    spec_r = np.fft.rfft(ir_right, n=n_fft, axis=-1)
    avg_pow = 0.5 * (np.mean(np.abs(spec_l) ** 2, axis=0) + np.mean(np.abs(spec_r) ** 2, axis=0))
    df_mag = np.sqrt(np.maximum(avg_pow, 1e-18))

    # Gentle smoothing across frequency bins in dB space (avoids spiky inverse EQ)
    df_db = 20.0 * np.log10(df_mag)
    smooth_bins = max(3, int(round(len(freqs) * 0.025)))
    if smooth_bins % 2 == 0:
        smooth_bins += 1
    kernel = np.hanning(smooth_bins)
    kernel /= np.sum(kernel)
    df_smooth_db = np.convolve(np.pad(df_db, smooth_bins // 2, mode="edge"), kernel, mode="valid")

    mid_mask = (freqs >= 500.0) & (freqs <= 2000.0)
    ref_db = float(np.median(df_smooth_db[mid_mask])) if np.any(mid_mask) else float(np.median(df_smooth_db))

    eq_db = ref_db - df_smooth_db
    # Taper correction below 100 Hz and above 18 kHz to prevent sub/Nyquist blow-up
    low_taper = np.clip((freqs - 40.0) / 80.0, 0.0, 1.0)
    high_taper = np.clip((20000.0 - freqs) / 3000.0, 0.0, 1.0)
    eq_db = eq_db * low_taper * high_taper
    eq_db = np.clip(eq_db, -12.0, float(max_boost_db))

    # Optional light high-shelf correction (smooth sigmoid transition in log-freq)
    if abs(high_shelf_db) > 1e-4:
        shelf = 1.0 / (1.0 + np.exp(-4.0 * (np.log2(np.maximum(freqs, 20.0) / float(high_shelf_hz)))))
        eq_db = eq_db + float(high_shelf_db) * shelf * high_taper

    eq_gain = 10.0 ** (eq_db / 20.0)
    out_l = np.fft.irfft(spec_l * eq_gain[None, :], n=n_fft, axis=-1)[:, :n_taps]
    out_r = np.fft.irfft(spec_r * eq_gain[None, :], n=n_fft, axis=-1)[:, :n_taps]

    # Normalize the equalized HRIR set so the diffuse-field midband gain equals
    # unity (0 dB). This guarantees the HRTF-binauralized high band (> 150 Hz)
    # matches the exact level of the bypassed low-frequency band (< 150 Hz)!
    eq_spec_l = np.fft.rfft(out_l, n=n_fft, axis=-1)
    eq_spec_r = np.fft.rfft(out_r, n=n_fft, axis=-1)
    eq_pow = 0.5 * (np.mean(np.abs(eq_spec_l) ** 2, axis=0) + np.mean(np.abs(eq_spec_r) ** 2, axis=0))
    eq_mid_mag = float(np.sqrt(np.median(eq_pow[mid_mask]))) if np.any(mid_mask) else float(np.sqrt(np.median(eq_pow)))
    if eq_mid_mag > 1e-12:
        norm_scale = 1.0 / eq_mid_mag
        out_l *= norm_scale
        out_r *= norm_scale

    return out_l.astype(np.float64), out_r.astype(np.float64)


@lru_cache(maxsize=8)
def _load_hrtf_cached(
    resolved_path: str,
    target_sr: int | None,
    diffuse_field_eq: bool,
    high_shelf_db: float,
) -> HrtfDataset:
    import sofar

    path = Path(resolved_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"HRTF SOFA file not found at '{path}'. "
            "Run 'python scripts/download_hrtf.py' to download MIT KEMAR."
        )

    sofa = sofar.read_sofa(str(path), verify=False)
    ir = np.asarray(sofa.Data_IR, dtype=np.float64)
    if ir.ndim != 3 or ir.shape[1] != 2:
        raise ValueError(f"Expected SOFA Data.IR shape (M, 2, N), got {ir.shape}")

    src_pos = np.asarray(sofa.SourcePosition, dtype=np.float64)
    azimuths = ((src_pos[:, 0] + 180.0) % 360.0) - 180.0
    elevations = src_pos[:, 1]
    raw_sr = sofa.Data_SamplingRate
    sr = int(round(float(raw_sr[0]) if np.ndim(raw_sr) > 0 else float(raw_sr)))
    title = getattr(sofa, "GLOBAL_Title", "") or path.stem

    dataset = HrtfDataset(
        name=str(title).strip() or path.stem,
        sample_rate=sr,
        azimuths_deg=azimuths,
        elevations_deg=elevations,
        ir_left=ir[:, 0, :],
        ir_right=ir[:, 1, :],
        source_path=path,
    )
    if target_sr is not None and target_sr != sr:
        dataset = dataset.resample(target_sr)
    if diffuse_field_eq:
        eq_l, eq_r = apply_diffuse_field_eq(
            dataset.ir_left,
            dataset.ir_right,
            dataset.sample_rate,
            high_shelf_db=high_shelf_db,
        )
        dataset = HrtfDataset(
            name=f"{dataset.name} (DF-EQ)",
            sample_rate=dataset.sample_rate,
            azimuths_deg=dataset.azimuths_deg.copy(),
            elevations_deg=dataset.elevations_deg.copy(),
            ir_left=eq_l,
            ir_right=eq_r,
            source_path=dataset.source_path,
        )
    return dataset


def load_hrtf(
    sofa_path: Path,
    target_sr: int | None = None,
    *,
    diffuse_field_eq: bool = False,
    high_shelf_db: float = 0.0,
) -> HrtfDataset:
    """Load (and LRU-cache) a SOFA HRTF file from disk using ``sofar``.

    Raises:
        FileNotFoundError: if the SOFA file does not exist.
        ValueError: if the file does not contain stereo (M, 2, N) impulse responses.
    """
    path = Path(sofa_path).resolve()
    return _load_hrtf_cached(str(path), target_sr, bool(diffuse_field_eq), round(float(high_shelf_db), 3))
