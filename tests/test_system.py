"""Unit tests for laptop AC/battery power detection and CPU/CUDA parity profiles."""

from __future__ import annotations

import pytest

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
    assert prof.overlap == pytest.approx(0.1)
    assert prof.shifts == 0
    assert prof.residual_groups == 3


def test_battery_mode_switches_to_cpu_with_identical_settings() -> None:
    prof = resolve_compute_profile(
        "auto",
        power_source_override="battery",
        cuda_override=True,  # even if CUDA reports available, battery prefers cool CPU
        default_segment_seconds=5,
        default_overlap=0.1,
        default_shifts=0,
        default_residual_groups=3,
    )
    assert prof.device == "cpu"
    assert prof.fp16 is False
    assert prof.segment_seconds == 5
    assert prof.overlap == pytest.approx(0.1)
    assert prof.shifts == 0
    assert prof.residual_groups == 3
    assert "battery" in prof.reason.lower()


def test_no_cuda_falls_back_to_cpu_with_identical_settings() -> None:
    prof = resolve_compute_profile(
        "auto",
        power_source_override="ac",
        cuda_override=False,
        default_segment_seconds=5,
        default_overlap=0.1,
        default_shifts=0,
        default_residual_groups=3,
    )
    assert prof.device == "cpu"
    assert prof.fp16 is False
    assert prof.segment_seconds == 5
    assert prof.overlap == pytest.approx(0.1)
    assert prof.shifts == 0
    assert prof.residual_groups == 3


def test_explicit_cpu_override_keeps_identical_settings() -> None:
    prof = resolve_compute_profile(
        "cpu",
        power_source_override="ac",
        cuda_override=True,
        default_segment_seconds=6,
        default_overlap=0.25,
        default_shifts=1,
        default_residual_groups=4,
    )
    assert prof.device == "cpu"
    assert prof.fp16 is False
    assert prof.segment_seconds == 6
    assert prof.overlap == pytest.approx(0.25)
    assert prof.shifts == 1
    assert prof.residual_groups == 4


@pytest.mark.parametrize(
    ("seg", "overlap", "shifts", "rg"),
    [
        (5, 0.1, 0, 3),
        (4, 0.05, 0, 2),
        (6, 0.25, 2, 4),
    ],
)
def test_cpu_and_cuda_profiles_never_diverge_on_separation_settings(
    seg: int, overlap: float, shifts: int, rg: int
) -> None:
    """Guardrail: fails immediately if CPU and CUDA differ in seg, overlap, shifts, or residual_groups."""
    cuda_prof = resolve_compute_profile(
        "auto",
        power_source_override="ac",
        cuda_override=True,
        default_segment_seconds=seg,
        default_overlap=overlap,
        default_shifts=shifts,
        default_residual_groups=rg,
    )
    cpu_explicit = resolve_compute_profile(
        "cpu",
        power_source_override="ac",
        cuda_override=True,
        default_segment_seconds=seg,
        default_overlap=overlap,
        default_shifts=shifts,
        default_residual_groups=rg,
    )
    cpu_battery = resolve_compute_profile(
        "auto",
        power_source_override="battery",
        cuda_override=True,
        default_segment_seconds=seg,
        default_overlap=overlap,
        default_shifts=shifts,
        default_residual_groups=rg,
    )
    cpu_no_gpu = resolve_compute_profile(
        "auto",
        power_source_override="ac",
        cuda_override=False,
        default_segment_seconds=seg,
        default_overlap=overlap,
        default_shifts=shifts,
        default_residual_groups=rg,
    )

    assert cuda_prof.device == "cuda"
    for cpu_prof in (cpu_explicit, cpu_battery, cpu_no_gpu):
        assert cpu_prof.device == "cpu"
        assert cpu_prof.segment_seconds == cuda_prof.segment_seconds == seg
        assert cpu_prof.overlap == pytest.approx(cuda_prof.overlap)
        assert cpu_prof.shifts == cuda_prof.shifts == shifts
        assert cpu_prof.residual_groups == cuda_prof.residual_groups == rg


def test_recommended_cpu_threads_are_capped() -> None:
    t_batt = recommended_cpu_threads("battery")
    t_ac = recommended_cpu_threads("ac")
    assert 1 <= t_batt <= 4
    assert 1 <= t_ac <= 6
    assert detect_power_source() in ("ac", "battery", "unknown")
