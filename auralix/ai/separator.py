"""3-Stage AI Audio Separation & Object Extraction Pipeline for Auralix.

Stage 1/3 — Demucs ``htdemucs_6s`` (CUDA fp16, inference_mode, shifts=0, overlap=0.1):
    Separates ``vocals``, ``drums``, ``bass``, ``guitar``, ``piano`` and computes
    the exact additive residual ``original - sum(stage1_stems)``.
Stage 2/3 — Lightweight CPU DSP (``librosa`` HPSS + ``sklearn`` NMF + soft Wiener masks):
    Splits the residual into 2-4 named stereo groups (e.g., pads/synth, strings/keys,
    high percussion, ambience) that sum back to the exact residual.
Stage 3/3 — AudioSet labeling (PANNs ``Cnn14`` on CPU) + Cleanup:
    Labels every object with a confidence probability and friendly name, drops
    silent objects (folding tiny leftover energy into ``Ambience``), merges
    near-duplicate residual groups, and guarantees NO object is ever named "Other".
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from math import gcd
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from auralix.ai.labeler import LabelPrediction, TaggerFn, label_audio_object
from auralix.ai.residual_splitter import split_residual
from auralix.config import load_config
from auralix.system import ComputeProfile, apply_cpu_thread_limits, resolve_compute_profile

STAGE1_STEM_NAMES: tuple[str, ...] = ("vocals", "drums", "bass", "guitar", "piano")
SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aac"})
MIN_DURATION_SECONDS: float = 1.0
DEMUCS_SAMPLE_RATE: int = 44100

# Backwards-safe internal fallback names for Stage 1 trusted stems
_STAGE1_FALLBACKS: dict[str, tuple[str, str]] = {
    "vocals": ("Vocals", "vocals"),
    "drums": ("Drums", "drums"),
    "bass": ("Bass", "bass"),
    "guitar": ("Guitar", "guitar"),
    "piano": ("Piano", "piano"),
}

ProgressCallback = Callable[[float, str], None]
BackendSeparatorFn = Callable[
    [np.ndarray, int, str, int, str, ProgressCallback],
    tuple[dict[str, np.ndarray], str],
]


class AudioValidationError(ValueError):
    """Raised when an input audio file is missing, unsupported, corrupt, or too short."""


class SeparationError(RuntimeError):
    """Raised when AI stem separation fails unrecoverably."""


@dataclass(frozen=True)
class AudioObjectMeta:
    """Metadata describing one finalized 3D audio object produced by the pipeline."""

    id: str
    name: str
    label: str
    raw_label: str
    confidence: float
    role: str
    rms: float
    used_fallback: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SeparationResult:
    """Paths, telemetry, reconstruction quality, and per-object metadata."""

    cache_key: str
    cache_dir: Path
    stems: dict[str, Path]
    object_metadata: dict[str, dict[str, Any]]
    source_filename: str
    sha256: str
    sample_rate: int
    duration_s: float
    original_duration_s: float
    preview: bool
    was_mono: bool
    model_name: str
    segment_seconds: int
    overlap: float
    shifts: int
    residual_groups: int
    device_used: str
    elapsed_s: float
    stage1_elapsed_s: float
    reconstruction_snr_db: float
    peak_gpu_temp_c: float | None = None
    cached: bool = False

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["cache_dir"] = str(self.cache_dir)
        data["stems"] = {k: str(v) for k, v in self.stems.items()}
        return data


def _emit(callback: ProgressCallback | None, percent: float, message: str) -> None:
    if callback is not None:
        callback(max(0.0, min(100.0, float(percent))), message)


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    if not slug or slug == "other":
        return "ambience"
    return slug[:40]


def _rms(audio: np.ndarray) -> float:
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))


def compute_reconstruction_snr_db(original: np.ndarray, objects: dict[str, np.ndarray]) -> float:
    """Compute Signal-to-Noise Ratio (dB) between original audio and sum of all objects."""
    if original.size == 0 or not objects:
        return 0.0
    orig = np.asarray(original, dtype=np.float64)
    reconstructed = np.zeros_like(orig, dtype=np.float64)
    for arr in objects.values():
        a = np.asarray(arr, dtype=np.float64)
        n = min(len(reconstructed), len(a))
        reconstructed[:n] += a[:n]
    error = orig - reconstructed
    sig_pow = float(np.sum(orig * orig))
    err_pow = float(np.sum(error * error))
    if err_pow <= 1e-18:
        return 120.0
    return round(float(10.0 * np.log10((sig_pow + 1e-18) / err_pow)), 2)


def compute_file_sha256(path: Path) -> str:
    """Stream-hash a file with SHA-256 for deterministic disk caching."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _query_gpu_temp_c() -> float | None:
    """Read current GPU temperature (°C) from nvidia-smi, or None if unavailable."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return float(proc.stdout.strip().splitlines()[0].strip())
    except Exception:
        return None
    return None


class _GpuTempMonitor:
    """Samples peak GPU temperature during Demucs inference."""

    def __init__(self) -> None:
        self.peak_c: float | None = _query_gpu_temp_c()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        def _loop() -> None:
            while not self._stop.is_set():
                temp = _query_gpu_temp_c()
                if temp is not None and (self.peak_c is None or temp > self.peak_c):
                    self.peak_c = temp
                self._stop.wait(0.75)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> float | None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        final = _query_gpu_temp_c()
        if final is not None and (self.peak_c is None or final > self.peak_c):
            self.peak_c = final
        return self.peak_c


def _decode_with_ffmpeg(audio_path: Path, target_sr: int) -> tuple[np.ndarray, int]:
    """Decode compressed formats (MP3/M4A/AAC) via FFmpeg to a temporary WAV."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise AudioValidationError(
            f"Cannot decode '{audio_path.suffix}' directly and FFmpeg was not found on PATH. "
            "Convert the file to WAV/FLAC or install FFmpeg."
        )

    with tempfile.TemporaryDirectory(prefix="auralix_decode_") as tmp_dir:
        tmp_wav = Path(tmp_dir) / "decoded.wav"
        cmd = [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(audio_path),
            "-ar",
            str(target_sr),
            "-ac",
            "2",
            "-f",
            "wav",
            str(tmp_wav),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not tmp_wav.is_file():
            detail = (proc.stderr or "").strip() or "unknown FFmpeg error"
            raise AudioValidationError(f"Could not decode '{audio_path.name}': {detail}")
        audio, sr = sf.read(str(tmp_wav), dtype="float32", always_2d=True)
        return audio, int(sr)


def load_audio_for_separation(
    audio_path: Path,
    target_sr: int = DEMUCS_SAMPLE_RATE,
    preview: bool = False,
    preview_seconds: float = 30.0,
    min_duration_s: float = MIN_DURATION_SECONDS,
) -> tuple[np.ndarray, int, float, bool]:
    """Validate, decode, optionally slice preview, and normalize to stereo float32."""
    path = Path(audio_path)
    if not path.is_file():
        raise AudioValidationError(f"Audio file not found: '{path.name}'.")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise AudioValidationError(
            f"Unsupported audio format '{ext or '(none)'}'. Supported formats: {supported}."
        )

    try:
        audio, src_sr = sf.read(str(path), dtype="float32", always_2d=True)
        src_sr = int(src_sr)
    except Exception:
        audio, src_sr = _decode_with_ffmpeg(path, target_sr=target_sr)

    if audio.shape[0] == 0:
        raise AudioValidationError(f"Audio file '{path.name}' is empty (0 samples).")

    original_duration_s = audio.shape[0] / float(src_sr)
    if original_duration_s < min_duration_s:
        raise AudioValidationError(
            f"Audio file '{path.name}' is too short ({original_duration_s:.2f} s). "
            f"Please provide at least {min_duration_s:.1f} s of audio."
        )

    if preview and original_duration_s > preview_seconds:
        max_samples = int(round(preview_seconds * src_sr))
        audio = audio[:max_samples, :]

    was_mono = False
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
        was_mono = True
    elif audio.shape[1] > 2:
        audio = audio[:, :2]

    if src_sr != target_sr:
        factor = gcd(src_sr, target_sr)
        audio = resample_poly(audio, target_sr // factor, src_sr // factor, axis=0).astype(
            np.float32
        )
        src_sr = target_sr

    return np.ascontiguousarray(audio, dtype=np.float32), src_sr, original_duration_s, was_mono


def _select_device(requested: str) -> str:
    req = (requested or "auto").lower().strip()
    if req == "cpu":
        return "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if req == "cuda":
            return "cpu"
    except Exception:
        return "cpu"
    return "cpu"


def _run_demucs_6s_on_device(
    stereo_audio: np.ndarray,
    sample_rate: int,
    model_name: str,
    segment_seconds: int,
    device: str,
    fp16: bool,
    shifts: int,
    overlap: float,
    progress_cb: ProgressCallback | None,
) -> dict[str, np.ndarray]:
    """Run Demucs ``htdemucs_6s`` with low-VRAM, low-heat settings."""
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    _emit(progress_cb, 10.0, f"Stage 1/3: Loading Demucs '{model_name}' on {device.upper()}...")
    model = get_model(model_name)
    model.to(device)
    model.eval()

    max_seg = int(getattr(model, "segment", 7) or 7)
    effective_seg = max(2, min(int(segment_seconds), max_seg))
    use_fp16 = bool(fp16 and device == "cuda")

    wav_tensor = torch.from_numpy(stereo_audio.T).unsqueeze(0).to(device=device, dtype=torch.float32)
    ref = wav_tensor.mean(0)
    ref_mean = ref.mean()
    ref_std = ref.std().clamp(min=1e-8)
    wav_norm = (wav_tensor - ref_mean) / ref_std

    def _infer(chunk_tensor):
        with torch.inference_mode():
            if use_fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = apply_model(
                        model,
                        chunk_tensor,
                        device=device,
                        shifts=int(shifts),
                        split=True,
                        overlap=float(overlap),
                        segment=effective_seg,
                        progress=False,
                    )[0]
                return out.float()
            return apply_model(
                model,
                chunk_tensor,
                device=device,
                shifts=int(shifts),
                split=True,
                overlap=float(overlap),
                segment=effective_seg,
                progress=False,
            )[0]

    model_sources = list(model.sources)
    total_samples = stereo_audio.shape[0]
    chunk_samples = max(sample_rate * 15, sample_rate * effective_seg)

    try:
        if total_samples <= chunk_samples:
            mode_tag = "fp16" if use_fp16 else "fp32"
            _emit(
                progress_cb,
                22.0,
                f"Stage 1/3: Separating 6 stems ({device.upper()} {mode_tag}, seg={effective_seg}s, shifts={shifts})...",
            )
            sources = _infer(wav_norm) * ref_std + ref_mean
            sources_np = sources.detach().cpu().numpy()
        else:
            hop_samples = chunk_samples
            fade_samples = min(sample_rate, effective_seg * sample_rate // 4)
            n_sources = len(model_sources)
            out_acc = np.zeros((n_sources, 2, total_samples), dtype=np.float32)
            weight_acc = np.zeros((1, 1, total_samples), dtype=np.float32)

            starts = list(range(0, total_samples, hop_samples))
            mode_tag = "fp16" if use_fp16 else "fp32"
            for idx, start in enumerate(starts):
                win_start = max(0, start - fade_samples)
                win_end = min(total_samples, start + hop_samples + fade_samples)
                sub_wav = wav_norm[:, :, win_start:win_end]

                pct = 18.0 + 38.0 * (idx / max(1, len(starts)))
                _emit(
                    progress_cb,
                    pct,
                    f"Stage 1/3: Separating chunk {idx + 1}/{len(starts)} ({device.upper()} {mode_tag}, seg={effective_seg}s)...",
                )
                sub_out = (_infer(sub_wav) * ref_std + ref_mean).detach().cpu().numpy()

                length = win_end - win_start
                win_w = np.ones(length, dtype=np.float32)
                if win_start > 0 and fade_samples > 0:
                    ramp = np.linspace(0.0, 1.0, min(fade_samples, length), dtype=np.float32)
                    win_w[: len(ramp)] = ramp
                if win_end < total_samples and fade_samples > 0:
                    ramp = np.linspace(1.0, 0.0, min(fade_samples, length), dtype=np.float32)
                    win_w[-len(ramp) :] = ramp

                out_acc[:, :, win_start:win_end] += sub_out * win_w[None, None, :]
                weight_acc[:, :, win_start:win_end] += win_w[None, None, :]

            sources_np = out_acc / np.maximum(weight_acc, 1e-8)
    finally:
        # Always free GPU VRAM immediately after separation job
        del wav_tensor, wav_norm, model
        if device == "cuda":
            torch.cuda.empty_cache()

    stem_arrays: dict[str, np.ndarray] = {}
    for i, name in enumerate(model_sources):
        if name in STAGE1_STEM_NAMES:
            stem_arrays[name] = np.ascontiguousarray(sources_np[i].T, dtype=np.float32)

    # Guarantee all 5 named stems exist even if a test/custom 4-stem model is used
    for name in STAGE1_STEM_NAMES:
        if name not in stem_arrays:
            stem_arrays[name] = np.zeros_like(stereo_audio, dtype=np.float32)

    return stem_arrays


def _default_stage1_backend(
    stereo_audio: np.ndarray,
    sample_rate: int,
    model_name: str,
    segment_seconds: int,
    requested_device: str,
    progress_cb: ProgressCallback,
    *,
    fp16: bool = True,
    shifts: int = 0,
    overlap: float = 0.1,
    profile: ComputeProfile | None = None,
) -> tuple[dict[str, np.ndarray], str]:
    """Run Stage 1 Demucs using power-aware GPU fp16 or CPU with IDENTICAL separation settings.

    Never silently alters segment_seconds, overlap, shifts, or residual_groups.
    If CUDA runs out of memory, raises a clear SeparationError naming the active settings.
    """
    eff_profile = profile or resolve_compute_profile(
        requested_device,
        default_segment_seconds=segment_seconds,
        default_fp16=fp16,
        default_shifts=shifts,
        default_overlap=overlap,
    )
    if eff_profile.device == "cuda":
        try:
            stems = _run_demucs_6s_on_device(
                stereo_audio,
                sample_rate,
                model_name,
                eff_profile.segment_seconds,
                "cuda",
                eff_profile.fp16,
                eff_profile.shifts,
                eff_profile.overlap,
                progress_cb,
            )
            return stems, "cuda"
        except Exception as exc:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            is_oom = "out of memory" in str(exc).lower() or exc.__class__.__name__ == "OutOfMemoryError"
            if is_oom:
                raise SeparationError(
                    "CUDA ran out of memory during Stage 1 Demucs separation with "
                    f"segment_seconds={eff_profile.segment_seconds}, overlap={eff_profile.overlap}, "
                    f"shifts={eff_profile.shifts}, residual_groups={eff_profile.residual_groups}. "
                    "Settings were NOT changed silently. Lower segment_seconds/overlap explicitly "
                    "or re-run on CPU."
                ) from exc
            _emit(
                progress_cb,
                14.0,
                f"Stage 1/3: CUDA failed ({exc}); falling back to CPU with identical settings "
                f"(seg={eff_profile.segment_seconds}s, overlap={eff_profile.overlap}, shifts={eff_profile.shifts})...",
            )

    # CPU execution: cap PyTorch threads, but keep segment/overlap/shifts identical to CUDA
    apply_cpu_thread_limits(eff_profile.cpu_threads)
    _emit(
        progress_cb,
        14.0,
        f"Stage 1/3: {eff_profile.reason} ({eff_profile.cpu_threads} threads, "
        f"seg={eff_profile.segment_seconds}s, overlap={eff_profile.overlap}, shifts={eff_profile.shifts})...",
    )
    try:
        stems = _run_demucs_6s_on_device(
            stereo_audio,
            sample_rate,
            model_name,
            eff_profile.segment_seconds,
            "cpu",
            False,  # fp32 on CPU
            eff_profile.shifts,
            eff_profile.overlap,
            progress_cb,
        )
        return stems, "cpu"
    except Exception as exc:
        raise SeparationError(
            "Stage 1 Demucs separation failed on CPU with "
            f"segment_seconds={eff_profile.segment_seconds}, overlap={eff_profile.overlap}, "
            f"shifts={eff_profile.shifts}, residual_groups={eff_profile.residual_groups}: {exc}"
        ) from exc


def _cleanup_and_label_objects(
    stereo_original: np.ndarray,
    stage1_stems: dict[str, np.ndarray],
    residual_objects: list,
    sample_rate: int,
    *,
    silence_rms_threshold: float,
    silence_rel_threshold: float,
    tagger_enabled: bool,
    tagger_confidence_threshold: float,
    tagger_fn: TaggerFn | None,
    progress_cb: ProgressCallback | None,
) -> tuple[dict[str, np.ndarray], dict[str, AudioObjectMeta]]:
    """Stage 3: Label every object, remove silent objects, merge duplicates, keep Ambience."""
    mix_rms = _rms(stereo_original)
    eff_silence_thresh = max(float(silence_rms_threshold), float(silence_rel_threshold) * mix_rms)

    # Collect raw candidates: (id, audio, fallback_label, fallback_role, trusted_stage1)
    candidates: list[tuple[str, np.ndarray, str, str, bool]] = []
    for name in STAGE1_STEM_NAMES:
        if name in stage1_stems:
            fb_label, fb_role = _STAGE1_FALLBACKS[name]
            candidates.append((name, stage1_stems[name], fb_label, fb_role, True))
    for obj in residual_objects:
        candidates.append((obj.object_id, obj.audio, obj.fallback_label, obj.role, False))

    # Separate silent objects immediately (fold their tiny energy into ambience)
    ambience_pool = np.zeros_like(stereo_original, dtype=np.float32)
    audible: list[tuple[str, np.ndarray, str, str, bool, float]] = []
    for obj_id, audio, fb_label, fb_role, is_s1 in candidates:
        obj_rms = _rms(audio)
        if obj_id == "ambience":
            ambience_pool += audio
            continue
        if obj_rms < eff_silence_thresh:
            ambience_pool += audio
            continue
        audible.append((obj_id, audio, fb_label, fb_role, is_s1, obj_rms))

    # Stage 3/3: Tag each audible object with PANNs AudioSet (CPU)
    labeled_items: list[tuple[str, np.ndarray, LabelPrediction, bool, float]] = []
    total = max(1, len(audible))
    for idx, (obj_id, audio, fb_label, fb_role, is_s1, obj_rms) in enumerate(audible):
        pct = 74.0 + 18.0 * (idx / total)
        _emit(progress_cb, pct, f"Stage 3/3: Labeling {fb_label} ({idx + 1}/{total})...")
        pred = label_audio_object(
            audio,
            sample_rate,
            fallback_label=fb_label,
            fallback_role=fb_role,
            threshold=tagger_confidence_threshold,
            enabled=tagger_enabled,
            tagger_fn=tagger_fn,
            prefer_stem_role=is_s1,
        )
        # Safety invariant: never allow the word "Other" as a final label
        if pred.friendly_label.strip().lower() == "other":
            pred = LabelPrediction(fb_label, pred.raw_label, pred.confidence, fb_role, True)
        labeled_items.append((obj_id, audio, pred, is_s1, obj_rms))

    # Merge near-duplicate Stage 2 (non-trusted) objects that ended up with the same friendly label
    final_arrays: dict[str, np.ndarray] = {}
    final_meta: dict[str, AudioObjectMeta] = {}
    seen_stage2_by_label: dict[str, str] = {}

    for obj_id, audio, pred, is_s1, obj_rms in labeled_items:
        safe_id = _slugify(obj_id)
        label_key = pred.friendly_label.strip().lower()

        if not is_s1 and label_key in seen_stage2_by_label:
            target_id = seen_stage2_by_label[label_key]
            merged_audio = final_arrays[target_id] + audio
            prev = final_meta[target_id]
            best_conf = max(prev.confidence, pred.confidence)
            final_arrays[target_id] = merged_audio
            final_meta[target_id] = AudioObjectMeta(
                id=target_id,
                name=prev.name,
                label=prev.label,
                raw_label=prev.raw_label,
                confidence=round(best_conf, 3),
                role=prev.role,
                rms=round(_rms(merged_audio), 6),
                used_fallback=prev.used_fallback and pred.used_fallback,
            )
            continue

        # Ensure unique ID
        unique_id = safe_id
        suffix = 2
        while unique_id in final_arrays:
            unique_id = f"{safe_id}_{suffix}"
            suffix += 1

        final_arrays[unique_id] = np.ascontiguousarray(audio, dtype=np.float32)
        final_meta[unique_id] = AudioObjectMeta(
            id=unique_id,
            name=pred.friendly_label,
            label=pred.friendly_label,
            raw_label=pred.raw_label,
            confidence=round(pred.confidence, 3),
            role=pred.role,
            rms=round(obj_rms, 6),
            used_fallback=pred.used_fallback,
        )
        if not is_s1:
            seen_stage2_by_label[label_key] = unique_id

    # Always keep Ambience if it has meaningful residual energy (preserves exact SNR)
    amb_rms = _rms(ambience_pool)
    if amb_rms >= 1e-5:
        final_arrays["ambience"] = np.ascontiguousarray(ambience_pool, dtype=np.float32)
        final_meta["ambience"] = AudioObjectMeta(
            id="ambience",
            name="Ambience",
            label="Ambience",
            raw_label="residual_ambience",
            confidence=1.0,
            role="ambience",
            rms=round(amb_rms, 6),
            used_fallback=True,
        )

    return final_arrays, final_meta


def _cache_key(
    sha256: str,
    model_name: str,
    preview: bool,
    preview_seconds: int,
    *,
    segment_seconds: int,
    overlap: float,
    shifts: int,
    residual_groups: int,
) -> str:
    mode = f"p{int(preview_seconds)}s" if preview else "full"
    ov_tag = f"{float(overlap):.4f}".rstrip("0").rstrip(".") or "0"
    return (
        f"{sha256[:16]}_{model_name}_{mode}"
        f"_s{int(segment_seconds)}_ov{ov_tag}_sh{int(shifts)}_rg{int(residual_groups)}_v3"
    )


def _load_cached_result(
    cache_dir: Path,
    key: str,
    *,
    expected_tagger_threshold: float | None = None,
) -> SeparationResult | None:
    meta_path = cache_dir / "metadata.json"
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for required_field in ("segment_seconds", "overlap", "shifts", "residual_groups"):
            if required_field not in meta:
                return None
        if expected_tagger_threshold is not None:
            cached_thresh = meta.get("tagger_confidence_threshold")
            if cached_thresh is None or abs(float(cached_thresh) - float(expected_tagger_threshold)) > 1e-6:
                return None
        obj_meta = meta.get("object_metadata", {})
        if not obj_meta:
            return None
        stems: dict[str, Path] = {}
        for obj_id in obj_meta.keys():
            if obj_id.lower() == "other":
                return None
            stem_path = cache_dir / f"{obj_id}.wav"
            if not stem_path.is_file():
                return None
            stems[obj_id] = stem_path
        return SeparationResult(
            cache_key=key,
            cache_dir=cache_dir,
            stems=stems,
            object_metadata=obj_meta,
            source_filename=str(meta["source_filename"]),
            sha256=str(meta["sha256"]),
            sample_rate=int(meta["sample_rate"]),
            duration_s=float(meta["duration_s"]),
            original_duration_s=float(meta["original_duration_s"]),
            preview=bool(meta["preview"]),
            was_mono=bool(meta["was_mono"]),
            model_name=str(meta["model_name"]),
            segment_seconds=int(meta["segment_seconds"]),
            overlap=float(meta["overlap"]),
            shifts=int(meta["shifts"]),
            residual_groups=int(meta["residual_groups"]),
            device_used=str(meta["device_used"]),
            elapsed_s=float(meta["elapsed_s"]),
            stage1_elapsed_s=float(meta.get("stage1_elapsed_s", meta["elapsed_s"])),
            reconstruction_snr_db=float(meta.get("reconstruction_snr_db", 0.0)),
            peak_gpu_temp_c=meta.get("peak_gpu_temp_c"),
            cached=True,
        )
    except Exception:
        return None


def separate_song(
    audio_path: Path,
    *,
    cache_root: Path | None = None,
    preview: bool = False,
    preview_seconds: int | None = None,
    model_name: str | None = None,
    segment_seconds: int | None = None,
    overlap: float | None = None,
    shifts: int | None = None,
    residual_groups: int | None = None,
    device: str | None = None,
    force: bool = False,
    progress_cb: ProgressCallback | None = None,
    backend_fn: BackendSeparatorFn | None = None,
    tagger_fn: TaggerFn | None = None,
) -> SeparationResult:
    """Run the 3-stage AI upmixing pipeline with SHA-256 disk caching."""
    cfg = load_config()
    path = Path(audio_path)
    target_cache_root = Path(cache_root) if cache_root is not None else cfg.paths.cache_dir
    eff_model = model_name or cfg.ai.model_name
    eff_preview_s = int(preview_seconds if preview_seconds is not None else cfg.ai.preview_seconds)
    eff_segment = int(segment_seconds if segment_seconds is not None else cfg.ai.segment_seconds)
    eff_overlap = float(overlap if overlap is not None else cfg.ai.overlap)
    eff_shifts = int(shifts if shifts is not None else cfg.ai.shifts)
    eff_residual_groups = int(
        residual_groups if residual_groups is not None else cfg.ai.residual_groups
    )
    eff_device = device or cfg.ai.device

    if not path.is_file():
        raise AudioValidationError(f"Audio file not found: '{path.name}'.")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise AudioValidationError(
            f"Unsupported audio format '{path.suffix.lower() or '(none)'}'. "
            f"Supported formats: {supported}."
        )

    _emit(progress_cb, 2.0, "Checking disk cache...")
    sha256 = compute_file_sha256(path)
    key = _cache_key(
        sha256,
        eff_model,
        preview,
        eff_preview_s,
        segment_seconds=eff_segment,
        overlap=eff_overlap,
        shifts=eff_shifts,
        residual_groups=eff_residual_groups,
    )
    cache_dir = target_cache_root / key

    if not force:
        cached = _load_cached_result(
            cache_dir,
            key,
            expected_tagger_threshold=cfg.ai.tagger_confidence_threshold,
        )
        if cached is not None:
            _emit(progress_cb, 100.0, "Loaded separated audio objects from cache.")
            return cached

    _emit(progress_cb, 5.0, "Validating and decoding audio...")
    stereo, sr, orig_dur_s, was_mono = load_audio_for_separation(
        path,
        target_sr=DEMUCS_SAMPLE_RATE,
        preview=preview,
        preview_seconds=float(eff_preview_s),
    )
    if was_mono:
        _emit(progress_cb, 8.0, "Mono input detected — converted to dual-mono stereo.")

    t_total = time.perf_counter()

    # Resolve AC/battery power state & device while keeping parity settings identical
    profile = resolve_compute_profile(
        eff_device,
        default_segment_seconds=eff_segment,
        default_fp16=cfg.ai.fp16,
        default_shifts=eff_shifts,
        default_overlap=eff_overlap,
        default_residual_groups=eff_residual_groups,
    )
    eff_segment = profile.segment_seconds
    eff_overlap = profile.overlap
    eff_shifts = profile.shifts
    eff_residual_groups = profile.residual_groups
    if profile.device == "cpu":
        apply_cpu_thread_limits(profile.cpu_threads)

    # Stage 1/3: Demucs htdemucs_6s (CUDA fp16 on AC, or low-load CPU on battery / no GPU)
    temp_monitor = _GpuTempMonitor()
    temp_monitor.start()
    t_s1 = time.perf_counter()
    try:
        if backend_fn is not None:
            stage1_stems, device_used = backend_fn(
                stereo, sr, eff_model, eff_segment, eff_device, progress_cb or (lambda _p, _m: None)
            )
        else:
            stage1_stems, device_used = _default_stage1_backend(
                stereo,
                sr,
                eff_model,
                eff_segment,
                eff_device,
                progress_cb or (lambda _p, _m: None),
                fp16=profile.fp16,
                shifts=profile.shifts,
                overlap=profile.overlap,
                profile=profile,
            )
    finally:
        stage1_elapsed_s = time.perf_counter() - t_s1
        peak_gpu_temp_c = temp_monitor.stop()

    # Compute exact residual: original - (vocals + drums + bass + guitar + piano)
    summed_s1 = np.zeros_like(stereo, dtype=np.float32)
    for stem_name in STAGE1_STEM_NAMES:
        arr = stage1_stems.get(stem_name)
        if arr is not None:
            n = min(len(summed_s1), len(arr))
            summed_s1[:n] += arr[:n].astype(np.float32)
    residual = stereo - summed_s1

    # Stage 2/3: Split residual via HPSS + NMF + soft Wiener masks (CPU)
    _emit(progress_cb, 60.0, f"Stage 2/3: Splitting residual with HPSS + NMF (groups={eff_residual_groups}, CPU)...")
    residual_objects = split_residual(
        residual,
        sample_rate=sr,
        max_groups=eff_residual_groups,
    )

    # Stage 3/3: AudioSet labeling (PANNs CPU) + silence cleanup + dedupe
    final_arrays, final_meta = _cleanup_and_label_objects(
        stereo_original=stereo,
        stage1_stems=stage1_stems,
        residual_objects=residual_objects,
        sample_rate=sr,
        silence_rms_threshold=cfg.ai.silence_rms_threshold,
        silence_rel_threshold=cfg.ai.silence_rel_threshold,
        tagger_enabled=cfg.ai.tagger_enabled,
        tagger_confidence_threshold=cfg.ai.tagger_confidence_threshold,
        tagger_fn=tagger_fn,
        progress_cb=progress_cb,
    )

    snr_db = compute_reconstruction_snr_db(stereo, final_arrays)
    elapsed_s = time.perf_counter() - t_total

    _emit(progress_cb, 94.0, f"Saving {len(final_arrays)} audio objects to cache (SNR {snr_db:.1f} dB)...")
    cache_dir.mkdir(parents=True, exist_ok=True)
    stem_paths: dict[str, Path] = {}
    for obj_id, arr in final_arrays.items():
        out_wav = cache_dir / f"{obj_id}.wav"
        # Save float32 WAV inside cache so exact additive reconstruction SNR is preserved
        sf.write(str(out_wav), arr.astype(np.float32), sr, subtype="FLOAT")
        stem_paths[obj_id] = out_wav

    meta_dict = {k: v.to_dict() for k, v in final_meta.items()}
    duration_s = stereo.shape[0] / float(sr)
    disk_meta = {
        "cache_key": key,
        "source_filename": path.name,
        "sha256": sha256,
        "sample_rate": sr,
        "duration_s": round(duration_s, 4),
        "original_duration_s": round(orig_dur_s, 4),
        "preview": preview,
        "was_mono": was_mono,
        "model_name": eff_model,
        "segment_seconds": eff_segment,
        "overlap": eff_overlap,
        "shifts": eff_shifts,
        "residual_groups": eff_residual_groups,
        "tagger_confidence_threshold": float(cfg.ai.tagger_confidence_threshold),
        "device_used": device_used,
        "elapsed_s": round(elapsed_s, 3),
        "stage1_elapsed_s": round(stage1_elapsed_s, 3),
        "reconstruction_snr_db": snr_db,
        "peak_gpu_temp_c": peak_gpu_temp_c,
        "object_metadata": meta_dict,
    }
    (cache_dir / "metadata.json").write_text(json.dumps(disk_meta, indent=2), encoding="utf-8")

    _emit(
        progress_cb,
        100.0,
        f"Done — {len(final_arrays)} objects ({device_used.upper()}, {elapsed_s:.1f}s, SNR {snr_db:.1f} dB).",
    )
    return SeparationResult(
        cache_key=key,
        cache_dir=cache_dir,
        stems=stem_paths,
        object_metadata=meta_dict,
        source_filename=path.name,
        sha256=sha256,
        sample_rate=sr,
        duration_s=duration_s,
        original_duration_s=orig_dur_s,
        preview=preview,
        was_mono=was_mono,
        model_name=eff_model,
        segment_seconds=eff_segment,
        overlap=eff_overlap,
        shifts=eff_shifts,
        residual_groups=eff_residual_groups,
        device_used=device_used,
        elapsed_s=elapsed_s,
        stage1_elapsed_s=stage1_elapsed_s,
        reconstruction_snr_db=snr_db,
        peak_gpu_temp_c=peak_gpu_temp_c,
        cached=False,
    )
