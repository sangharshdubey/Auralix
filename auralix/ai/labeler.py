"""Stage 3: AudioSet instrument labeling using PANNs (Cnn14, CPU) + safe mapping.

Maps raw AudioSet class predictions to friendly instrument names, applies a
confidence threshold, and falls back to descriptive acoustic labels when
confidence is low or a class is too generic (never emitting "Other").
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.signal import resample_poly

logger = logging.getLogger(__name__)

PANNS_SAMPLE_RATE = 32000
MAX_TAGGER_SECONDS = 15.0

# Raw AudioSet label (lowercased) -> (friendly display name, staging role)
AUDIOSET_LABEL_MAP: dict[str, tuple[str, str]] = {
    # Vocals
    "singing": ("Vocals", "vocals"),
    "vocal music": ("Vocals", "vocals"),
    "male singing": ("Male vocals", "vocals"),
    "female singing": ("Female vocals", "vocals"),
    "child singing": ("Vocals", "vocals"),
    "choir": ("Choir", "vocals"),
    "rapping": ("Rap vocals", "vocals"),
    "speech": ("Spoken vocals", "vocals"),
    "male speech, man speaking": ("Spoken vocals", "vocals"),
    "female speech, woman speaking": ("Spoken vocals", "vocals"),
    "humming": ("Vocal pad", "vocals"),
    "chant": ("Vocal chant", "vocals"),
    # Drums & Percussion
    "drum kit": ("Drums", "drums"),
    "drum": ("Drums", "drums"),
    "drum machine": ("Drum machine", "drums"),
    "drums": ("Drums", "drums"),
    "snare drum": ("Snare drums", "drums"),
    "bass drum": ("Kick drum", "drums"),
    "kick drum": ("Kick drum", "drums"),
    "hi-hat": ("High percussion", "percussion"),
    "cymbal": ("Cymbals", "percussion"),
    "ride cymbal": ("Cymbals", "percussion"),
    "crash cymbal": ("Cymbals", "percussion"),
    "percussion": ("Percussion", "percussion"),
    "tambourine": ("High percussion", "percussion"),
    "shaker": ("High percussion", "percussion"),
    "maraca": ("High percussion", "percussion"),
    "cowbell": ("High percussion", "percussion"),
    "tabla": ("Hand percussion", "percussion"),
    "bongo": ("Hand percussion", "percussion"),
    "conga": ("Hand percussion", "percussion"),
    "clap": ("Hand claps", "percussion"),
    "clapping": ("Hand claps", "percussion"),
    "timpani": ("Timpani", "drums"),
    # Bass
    "bass guitar": ("Bass guitar", "bass"),
    "bassline": ("Bass", "bass"),
    "double bass": ("Double bass", "bass"),
    "sub-bass": ("Sub bass", "bass"),
    # Guitar
    "electric guitar": ("Electric guitar", "guitar"),
    "acoustic guitar": ("Acoustic guitar", "guitar"),
    "steel guitar, slide guitar": ("Acoustic guitar", "guitar"),
    "guitar": ("Guitar", "guitar"),
    "strum": ("Guitar", "guitar"),
    "plucked string instrument": ("Plucked strings", "guitar"),
    "ukulele": ("Acoustic guitar", "guitar"),
    "banjo": ("Acoustic guitar", "guitar"),
    "mandolin": ("Acoustic guitar", "guitar"),
    # Piano & Keys
    "piano": ("Piano", "piano"),
    "electric piano": ("Electric piano", "piano"),
    "keyboard (musical)": ("Keyboard", "piano"),
    "organ": ("Organ", "piano"),
    "hammond organ": ("Organ", "piano"),
    "electric organ": ("Organ", "piano"),
    "harpsichord": ("Keys", "piano"),
    "clavinet": ("Electric piano", "piano"),
    # Synth & Pads
    "synthesizer": ("Synthesizer", "synth"),
    "sampler": ("Synth texture", "synth"),
    "electronic music": ("Synth layer", "synth"),
    "ambient music": ("Ambient pad", "synth"),
    "drone": ("Drone pad", "synth"),
    "theremin": ("Synth lead", "synth"),
    # Strings & Orchestral
    "string section": ("Strings", "strings"),
    "violin, fiddle": ("Strings", "strings"),
    "viola": ("Strings", "strings"),
    "cello": ("Cello strings", "strings"),
    "bowed string instrument": ("Strings", "strings"),
    "pizzicato": ("Plucked strings", "strings"),
    "orchestra": ("Strings", "strings"),
    "harp": ("Harp", "strings"),
    # Brass & Winds
    "brass instrument": ("Brass", "synth"),
    "trumpet": ("Trumpet", "synth"),
    "trombone": ("Brass", "synth"),
    "saxophone": ("Saxophone", "synth"),
    "flute": ("Flute", "strings"),
    "clarinet": ("Woodwind", "strings"),
    "wind instrument, woodwind instrument": ("Woodwind", "strings"),
    "harmonica": ("Harmonica", "synth"),
}

# Labels too generic to use directly as a 3D object name
_GENERIC_LABELS: frozenset[str] = frozenset(
    {
        "music",
        "musical instrument",
        "song",
        "sound",
        "sound effect",
        "silence",
        "noise",
        "white noise",
        "pink noise",
        "static",
        "audio",
        "other",
    }
)


@dataclass(frozen=True)
class LabelPrediction:
    """Friendly label prediction for one separated audio object."""

    friendly_label: str
    raw_label: str
    confidence: float
    role: str
    used_fallback: bool


TaggerFn = Callable[[np.ndarray, int], list[tuple[str, float]]]

_panns_lock = threading.Lock()
_panns_model = None
_panns_labels: list[str] | None = None
_panns_failed = False


def map_audioset_label(
    raw_label: str,
    confidence: float,
    *,
    fallback_label: str = "Mid synth layer",
    fallback_role: str = "synth",
    threshold: float = 0.25,
) -> LabelPrediction:
    """Map an AudioSet raw label and probability to a friendly name with safe fallback."""
    cleaned = (raw_label or "").strip()
    key = cleaned.lower()
    conf = float(np.clip(confidence, 0.0, 1.0))

    if conf < threshold or not key or key in _GENERIC_LABELS:
        return LabelPrediction(
            friendly_label=fallback_label,
            raw_label=cleaned or "unknown",
            confidence=round(conf, 3),
            role=fallback_role,
            used_fallback=True,
        )

    if key in AUDIOSET_LABEL_MAP:
        friendly, role = AUDIOSET_LABEL_MAP[key]
        return LabelPrediction(
            friendly_label=friendly,
            raw_label=cleaned,
            confidence=round(conf, 3),
            role=role,
            used_fallback=False,
        )

    # Partial keyword matching for AudioSet variants (e.g., "Distorted electric guitar")
    for pattern, (friendly, role) in AUDIOSET_LABEL_MAP.items():
        if pattern in key:
            return LabelPrediction(
                friendly_label=friendly,
                raw_label=cleaned,
                confidence=round(conf, 3),
                role=role,
                used_fallback=False,
            )

    return LabelPrediction(
        friendly_label=fallback_label,
        raw_label=cleaned,
        confidence=round(conf, 3),
        role=fallback_role,
        used_fallback=True,
    )


_PANNS_LABELS_URL = "https://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv"
_PANNS_CKPT_URL = "https://zenodo.org/records/3987831/files/Cnn14_mAP%3D0.431.pth?download=1"


def _ensure_panns_assets() -> tuple[Path, Path]:
    """Download AudioSet labels CSV and Cnn14 checkpoint via urllib (no wget needed on Windows)."""
    import urllib.request

    data_dir = Path.home() / "panns_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    labels_path = data_dir / "class_labels_indices.csv"
    ckpt_path = data_dir / "Cnn14_mAP=0.431.pth"

    headers = {"User-Agent": "Auralix-AudioTagger/0.1"}
    if not labels_path.is_file() or labels_path.stat().st_size < 10_000:
        logger.info("Downloading PANNs AudioSet labels CSV...")
        req = urllib.request.Request(_PANNS_LABELS_URL, headers=headers)
        with urllib.request.urlopen(req, timeout=30) as resp:
            labels_path.write_bytes(resp.read())

    if not ckpt_path.is_file() or ckpt_path.stat().st_size < 300_000_000:
        logger.info("Downloading PANNs Cnn14 checkpoint (~327 MB)...")
        req = urllib.request.Request(_PANNS_CKPT_URL, headers=headers)
        tmp_path = ckpt_path.with_suffix(".pth.part")
        with urllib.request.urlopen(req, timeout=180) as resp, tmp_path.open("wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        tmp_path.replace(ckpt_path)

    return labels_path, ckpt_path


def _get_panns_tagger():
    """Lazy-load PANNs Cnn14 on CPU (once per process)."""
    global _panns_model, _panns_labels, _panns_failed
    if _panns_failed:
        return None, None
    with _panns_lock:
        if _panns_model is not None and _panns_labels is not None:
            return _panns_model, _panns_labels
        try:
            _, ckpt_path = _ensure_panns_assets()
            from panns_inference import AudioTagging, labels

            model = AudioTagging(checkpoint_path=str(ckpt_path), device="cpu")
            _panns_model = model
            _panns_labels = list(labels)
            return _panns_model, _panns_labels
        except Exception as exc:
            logger.warning("PANNs AudioSet tagger unavailable (%s); using acoustic fallbacks.", exc)
            _panns_failed = True
            return None, None


def _run_panns_cpu(audio: np.ndarray, sample_rate: int, top_k: int = 8) -> list[tuple[str, float]]:
    """Run PANNs Cnn14 clipwise inference on CPU and return top-k (label, prob) pairs."""
    model, labels = _get_panns_tagger()
    if model is None or labels is None or audio.size == 0:
        return []

    mono = np.mean(audio, axis=1) if audio.ndim == 2 else audio
    mono = np.asarray(mono, dtype=np.float32)

    # Cap to 15 s centered slice for fast CPU tagging
    max_len = int(MAX_TAGGER_SECONDS * sample_rate)
    if len(mono) > max_len:
        start = max(0, (len(mono) - max_len) // 2)
        mono = mono[start : start + max_len]

    if sample_rate != PANNS_SAMPLE_RATE:
        factor = gcd(int(sample_rate), PANNS_SAMPLE_RATE)
        mono = resample_poly(mono, PANNS_SAMPLE_RATE // factor, int(sample_rate) // factor).astype(np.float32)

    # PANNs Cnn14 needs at least ~1 second of audio to avoid tiny pooling errors
    min_len = PANNS_SAMPLE_RATE
    if len(mono) < min_len:
        padded = np.zeros(min_len, dtype=np.float32)
        padded[: len(mono)] = mono
        mono = padded

    batch = mono[None, :]
    clipwise_output, _ = model.inference(batch)
    probs = np.asarray(clipwise_output[0], dtype=np.float64)
    top_idx = np.argsort(probs)[::-1][:top_k]
    return [(labels[int(i)], float(probs[int(i)])) for i in top_idx]


def label_audio_object(
    audio: np.ndarray,
    sample_rate: int,
    *,
    fallback_label: str,
    fallback_role: str,
    threshold: float = 0.25,
    enabled: bool = True,
    tagger_fn: TaggerFn | None = None,
    prefer_stem_role: bool = False,
) -> LabelPrediction:
    """Tag one audio object and pick the best specific friendly instrument label.

    When ``prefer_stem_role`` is True (for known Demucs stems such as vocals,
    drums, bass, guitar, piano), we keep the trusted stem role while enriching
    the friendly label (e.g., ``Guitar`` -> ``Electric guitar`` or ``Acoustic guitar``).
    """
    if not enabled:
        return LabelPrediction(
            friendly_label=fallback_label,
            raw_label="tagger_disabled",
            confidence=0.0,
            role=fallback_role,
            used_fallback=True,
        )

    runner = tagger_fn or _run_panns_cpu
    try:
        preds = runner(audio, sample_rate)
    except Exception as exc:
        logger.warning("Audio tagging failed (%s); falling back to '%s'.", exc, fallback_label)
        preds = []

    best_fallback: LabelPrediction | None = None
    for raw_label, prob in preds:
        mapped = map_audioset_label(
            raw_label,
            prob,
            fallback_label=fallback_label,
            fallback_role=fallback_role,
            threshold=threshold,
        )
        if not mapped.used_fallback:
            if prefer_stem_role and mapped.role != fallback_role:
                # Keep the trusted Demucs stem label rather than letting bleed mislabel it
                continue
            return mapped
        if best_fallback is None:
            best_fallback = mapped

    if best_fallback is not None:
        return LabelPrediction(
            friendly_label=fallback_label,
            raw_label=best_fallback.raw_label,
            confidence=best_fallback.confidence,
            role=fallback_role,
            used_fallback=True,
        )

    return LabelPrediction(
        friendly_label=fallback_label,
        raw_label="unknown",
        confidence=0.0,
        role=fallback_role,
        used_fallback=True,
    )
