"""Stage 2: Lightweight CPU DSP splitter for the Demucs 6-stem residual.

Turns the leftover residual (`original - (vocals + drums + bass + guitar + piano)`)
into 2-4 meaningful stereo audio objects using:
  1. Librosa HPSS (Harmonic / Percussive Source Separation)
  2. NMF spectrogram factorization (scikit-learn) on the harmonic residual
  3. Spectral centroid + stereo Mid/Side analysis to assign descriptive roles
  4. Soft Wiener-style time-frequency masks that sum identically to 1.0, so all
     Stage 2 objects add back up to the exact original residual.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_FFT = 2048
HOP_LENGTH = 512


@dataclass(frozen=True)
class ResidualObject:
    """One named stereo object extracted from the Stage 1 residual."""

    object_id: str
    fallback_label: str
    role: str
    audio: np.ndarray  # shape (N, 2), float32


def _descriptor_for_harmonic_group(centroid_hz: float, stereo_width: float, idx: int) -> tuple[str, str, str]:
    """Choose a descriptive fallback name and role from spectral/stereo features."""
    if centroid_hz < 650.0:
        return (f"warm_pad_{idx}", "Warm pad layer", "synth")
    if centroid_hz < 2200.0:
        if stereo_width > 0.42:
            return (f"strings_pad_{idx}", "Strings / pad layer", "strings")
        return (f"mid_synth_{idx}", "Mid synth layer", "synth")
    if stereo_width > 0.45:
        return (f"high_shimmer_{idx}", "Airy synth pad", "strings")
    return (f"bright_keys_{idx}", "Bright synth / keys", "synth")


def split_residual(
    residual_stereo: np.ndarray,
    sample_rate: int,
    max_groups: int = 3,
) -> list[ResidualObject]:
    """Split a stereo residual waveform into 2-4 soft-masked stereo objects.

    Math in plain language:
        We transform both Left and Right channels into complex spectrograms
        (STFT_L, STFT_R) and compute the average magnitude spectrogram M_avg.
        1. HPSS splits M_avg into smooth horizontal energy (H = sustained pads,
           strings, keys) and sharp vertical transients (P = high percussion).
        2. NMF decomposes the harmonic magnitude spectrogram into a small number
           of basis spectra W and time activations H_act: H ≈ W @ H_act.
        3. Each component k produces a non-negative magnitude estimate S_k.
        4. Soft Wiener masks normalize across all groups at every bin:
               mask_k(f, t) = S_k(f, t) / (sum_j S_j(f, t) + eps)
           Because the masks sum to exactly 1.0 everywhere, applying them to
           (STFT_L, STFT_R) and inverting with iSTFT guarantees exact additive
           reconstruction of the original residual.
    """
    stereo = np.asarray(residual_stereo, dtype=np.float32)
    n_samples = stereo.shape[0]
    if n_samples == 0:
        return []

    max_groups = max(2, min(4, int(max_groups)))
    rms_total = float(np.sqrt(np.mean(stereo * stereo)))
    if rms_total < 1e-6:
        return [ResidualObject("ambience", "Ambience", "ambience", stereo)]

    # Lazy imports keep the slim API relay (Dockerfile.relay) importable
    # without installing librosa or scikit-learn when running in Cloud Mode.
    import librosa

    # Complex STFT per channel (preserving exact stereo phase & timing)
    stft_l = librosa.stft(stereo[:, 0], n_fft=N_FFT, hop_length=HOP_LENGTH)
    stft_r = librosa.stft(stereo[:, 1], n_fft=N_FFT, hop_length=HOP_LENGTH)
    mag_l = np.abs(stft_l)
    mag_r = np.abs(stft_r)
    mag_avg = 0.5 * (mag_l + mag_r)
    freqs = librosa.fft_frequencies(sr=sample_rate, n_fft=N_FFT)

    # 1. Harmonic / Percussive Source Separation on average magnitude
    harm_mag, perc_mag = librosa.decompose.hpss(mag_avg, kernel_size=17, margin=1.0)
    perc_energy = float(np.sum(perc_mag))
    harm_energy = float(np.sum(harm_mag))
    perc_share = perc_energy / (perc_energy + harm_energy + 1e-12)

    # Decide component budget (2-4 total groups including ambience)
    include_perc = perc_share > 0.14
    n_harm_nmf = max(1, min(2 if include_perc else 3, max_groups - (1 if include_perc else 0)))

    # 2. NMF factorization of the harmonic spectrogram
    component_mags: list[tuple[str, str, str, np.ndarray]] = []
    safe_harm = np.maximum(harm_mag, 0.0)
    if float(np.max(safe_harm)) > 1e-7 and n_harm_nmf >= 2 and safe_harm.shape[1] >= 4:
        from sklearn.decomposition import NMF

        nmf = NMF(
            n_components=n_harm_nmf,
            init="nndsvd",
            tol=2e-3,
            max_iter=300,
            random_state=42,
        )
        w_mat = nmf.fit_transform(safe_harm)  # (F, K)
        h_mat = nmf.components_               # (K, T)

        # Estimate stereo width per bin for descriptive role assignment
        side_mag = np.abs(stft_l - stft_r)
        mid_mag = np.abs(stft_l + stft_r) + 1e-12
        width_map = np.clip(side_mag / (mid_mag + side_mag), 0.0, 1.0)

        for k in range(n_harm_nmf):
            comp_mag = np.outer(w_mat[:, k], h_mat[k, :]).astype(np.float32)
            # Spectral centroid of basis vector W[:, k]
            w_sum = float(np.sum(w_mat[:, k])) + 1e-12
            centroid = float(np.sum(freqs * w_mat[:, k]) / w_sum)
            # Energy-weighted average stereo width for this component
            c_sum = float(np.sum(comp_mag)) + 1e-12
            width = float(np.sum(width_map * comp_mag) / c_sum)
            obj_id, fallback, role = _descriptor_for_harmonic_group(centroid, width, k + 1)
            component_mags.append((obj_id, fallback, role, comp_mag))
    else:
        component_mags.append(("mid_synth_1", "Mid synth layer", "synth", safe_harm.astype(np.float32)))

    if include_perc:
        component_mags.append(
            ("high_percussion", "High percussion layer", "percussion", np.maximum(perc_mag, 0.0).astype(np.float32))
        )
    else:
        # Fold subtle transient energy into ambience tail
        component_mags.append(
            ("ambience", "Ambience", "ambience", np.maximum(perc_mag, 0.0).astype(np.float32))
        )

    # 3. Soft Wiener masks summing identically to 1.0 at every time-frequency bin
    stack = np.stack([item[3] for item in component_mags], axis=0)  # (K, F, T)
    denom = np.sum(stack, axis=0, keepdims=True)
    # Bins with near-zero modeled energy go safely into the last component (ambience/tail)
    eps = 1e-12
    masks = np.where(denom > eps, stack / (denom + eps), 0.0)
    zero_mask = denom[0] <= eps
    if np.any(zero_mask):
        masks[-1][zero_mask] = 1.0

    # 4. Invert each masked complex STFT back to stereo time-domain waveform
    results: list[ResidualObject] = []
    acc = np.zeros_like(stereo, dtype=np.float32)
    for idx, (obj_id, fallback, role, _) in enumerate(component_mags):
        m = masks[idx]
        left_out = librosa.istft(stft_l * m, hop_length=HOP_LENGTH, length=n_samples)
        right_out = librosa.istft(stft_r * m, hop_length=HOP_LENGTH, length=n_samples)
        out_stereo = np.stack([left_out, right_out], axis=1).astype(np.float32)
        acc += out_stereo
        results.append(ResidualObject(obj_id, fallback, role, out_stereo))

    # Add tiny iSTFT boundary rounding error (~ -80 dB) into the last object so
    # sum(results) == residual_stereo to machine precision.
    diff = stereo - acc
    last = results[-1]
    results[-1] = ResidualObject(last.object_id, last.fallback_label, last.role, last.audio + diff)
    return results
