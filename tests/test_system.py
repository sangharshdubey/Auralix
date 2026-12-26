"""Unit tests for laptop AC/battery power detection and low-load CPU compute profiles."""

from __future__ import annotations

from auralix.system import detect_power_source, recommended_cpu_threads, resolve_compute_profile


def test_plugged_in_with_cuda_selects_gpu_fp16() -> None:
    prof = resolve_compute_profile(
        "auto",
        power_source_override="ac",
        cuda_override=True,
        default_segment_seconds=5,
        default_fp16=True,
        default_shifts=0,
        default_overlap=0.1,
        default_residual_groups=3,
    )
    assert prof.device == "cuda"
    assert prof.fp16 is True
    assert prof.segment_seconds == 5
    assert prof.residual_groups == 3


def test_battery_mode_switches_to_low_load_cpu() -> None:
    prof = resolve_compute_profile(
        "auto",
        power_source_override="battery",
        cuda_override=True,  # even if CUDA reports available, battery prefers cool CPU
        default_segment_seconds=5,
        default_residual_groups=3,
    )
    assert prof.device == "cpu"
    assert prof.fp16 is False
    assert prof.segment_seconds <= 4
    assert prof.overlap <= 0.05
    assert prof.shifts == 0
    assert prof.residual_groups == 2
    assert "battery" in prof.reason.lower()


def test_no_cuda_falls_back_to_low_load_cpu() -> None:
    prof = resolve_compute_profile(
        "auto",
        power_source_override="ac",
        cuda_override=False,
    )
    assert prof.device == "cpu"
    assert prof.fp16 is False
    assert prof.residual_groups == 2


def test_explicit_cpu_override_uses_low_load_profile() -> None:
    prof = resolve_compute_profile(
        "cpu",
        power_source_override="ac",
        cuda_override=True,
    )
    assert prof.device == "cpu"
    assert prof.fp16 is False


def test_recommended_cpu_threads_are_capped() -> None:
    t_batt = recommended_cpu_threads("battery")
    t_ac = recommended_cpu_threads("ac")
    assert 1 <= t_batt <= 4
    assert 1 <= t_ac <= 6
    assert detect_power_source() in ("ac", "battery", "unknown")
