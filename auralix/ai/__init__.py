"""AI 3-stage stem separation, residual DSP splitting, AudioSet labeling, and 3D placement."""

from auralix.ai.analyzer import StemMetrics, analyze_stem, analyze_stems
from auralix.ai.labeler import LabelPrediction, label_audio_object, map_audioset_label
from auralix.ai.placement import generate_initial_scene, place_stems
from auralix.ai.residual_splitter import ResidualObject, split_residual
from auralix.ai.separator import (
    STAGE1_STEM_NAMES,
    AudioObjectMeta,
    AudioValidationError,
    SeparationError,
    SeparationResult,
    compute_reconstruction_snr_db,
    load_audio_for_separation,
    separate_song,
)

__all__ = [
    "STAGE1_STEM_NAMES",
    "AudioObjectMeta",
    "AudioValidationError",
    "LabelPrediction",
    "ResidualObject",
    "SeparationError",
    "SeparationResult",
    "StemMetrics",
    "analyze_stem",
    "analyze_stems",
    "compute_reconstruction_snr_db",
    "generate_initial_scene",
    "label_audio_object",
    "load_audio_for_separation",
    "map_audioset_label",
    "place_stems",
    "separate_song",
    "split_residual",
]
