"""Power-aware device selection and low-load CPU tuning for laptops.

On Windows laptops (e.g. plugged in -> RTX 2050 CUDA ON, unplugged -> battery / GPU OFF),
this module detects:
  1. AC vs Battery power source via Win32 ``GetSystemPowerStatus`` (zero dependencies).
  2. Whether CUDA is actually usable via ``torch.cuda.is_available()``.
  3. A balanced CPU thread cap (roughly half of logical cores, clamped 2..4) so CPU
     inference stays responsive, cool, and battery-friendly.
"""

from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import dataclass
from typing import Literal

PowerSource = Literal["ac", "battery", "unknown"]


@dataclass(frozen=True)
class ComputeProfile:
    """Resolved compute settings for the current power & GPU state."""

    power_source: PowerSource
    cuda_available: bool
    gpu_name: str | None
    device: Literal["cuda", "cpu"]
    fp16: bool
    segment_seconds: int
    overlap: float
    shifts: int
    cpu_threads: int
    residual_groups: int
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "power_source": self.power_source,
            "cuda_available": self.cuda_available,
            "gpu_name": self.gpu_name,
            "device": self.device,
            "fp16": self.fp16,
            "segment_seconds": self.segment_seconds,
            "overlap": self.overlap,
            "shifts": self.shifts,
            "cpu_threads": self.cpu_threads,
            "residual_groups": self.residual_groups,
            "reason": self.reason,
        }


class _SystemPowerStatus(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", ctypes.c_byte),
        ("BatteryFlag", ctypes.c_byte),
        ("BatteryLifePercent", ctypes.c_byte),
        ("SystemStatusFlag", ctypes.c_byte),
        ("BatteryLifeTime", ctypes.c_ulong),
        ("BatteryFullLifeTime", ctypes.c_ulong),
    ]


def detect_power_source() -> PowerSource:
    """Return ``'ac'`` (plugged in), ``'battery'`` (unplugged), or ``'unknown'``."""
    if sys.platform != "win32":
        return "unknown"
    try:
        status = _SystemPowerStatus()
        ok = ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status))
        if not ok:
            return "unknown"
        if status.ACLineStatus == 1:
            return "ac"
        if status.ACLineStatus == 0:
            return "battery"
    except Exception:
        return "unknown"
    return "unknown"


def recommended_cpu_threads(power_source: PowerSource | None = None) -> int:
    """Pick a quiet, battery-friendly PyTorch CPU thread count.

    Uses ~50% of logical cores (clamped to 2..4 on battery, 2..6 on AC/unknown)
    so the UI, audio playback, and OS stay smooth while separating on CPU.
    """
    logical = max(1, os.cpu_count() or 4)
    src = power_source or detect_power_source()
    cap = 4 if src == "battery" else 6
    return max(1, min(cap, max(2, logical // 2)))


def probe_cuda() -> tuple[bool, str | None]:
    """Safely check if PyTorch CUDA is available and return (available, gpu_name)."""
    try:
        import torch

        if torch.cuda.is_available():
            return True, str(torch.cuda.get_device_name(0))
    except Exception:
        return False, None
    return False, None


def resolve_compute_profile(
    requested_device: str = "auto",
    *,
    default_segment_seconds: int = 5,
    default_fp16: bool = True,
    default_shifts: int = 0,
    default_overlap: float = 0.1,
    default_residual_groups: int = 3,
    power_source_override: PowerSource | None = None,
    cuda_override: bool | None = None,
) -> ComputeProfile:
    """Choose the best GPU or low-load CPU profile given power state & hardware."""
    req = (requested_device or "auto").lower().strip()
    power = power_source_override if power_source_override is not None else detect_power_source()

    if cuda_override is None:
        cuda_ok, gpu_name = probe_cuda()
    else:
        cuda_ok, gpu_name = bool(cuda_override), ("Mock GPU" if cuda_override else None)

    threads = recommended_cpu_threads(power)

    # Keep quality/parity parameters identical across CUDA and CPU.
    # Only device, fp16 precision, and CPU thread caps vary by power/hardware state.
    seg = int(default_segment_seconds)
    ov = float(default_overlap)
    sh = int(default_shifts)
    rg = int(default_residual_groups)

    # Prefer CPU whenever explicitly requested, when CUDA is missing, OR when unplugged on battery in auto mode
    if req == "cpu":
        return ComputeProfile(
            power_source=power,
            cuda_available=cuda_ok,
            gpu_name=gpu_name,
            device="cpu",
            fp16=False,
            segment_seconds=seg,
            overlap=ov,
            shifts=sh,
            cpu_threads=threads,
            residual_groups=rg,
            reason="CPU explicitly selected (same separation settings, low-load threads)",
        )

    if req == "auto" and power == "battery":
        return ComputeProfile(
            power_source=power,
            cuda_available=cuda_ok,
            gpu_name=gpu_name,
            device="cpu",
            fp16=False,
            segment_seconds=seg,
            overlap=ov,
            shifts=sh,
            cpu_threads=threads,
            residual_groups=rg,
            reason="Laptop on battery — switched to CPU (same separation settings, low-load threads)",
        )

    if cuda_ok:
        return ComputeProfile(
            power_source=power,
            cuda_available=True,
            gpu_name=gpu_name,
            device="cuda",
            fp16=bool(default_fp16),
            segment_seconds=seg,
            overlap=ov,
            shifts=sh,
            cpu_threads=threads,
            residual_groups=rg,
            reason=f"Plugged in with {gpu_name or 'CUDA GPU'} (fp16 low-heat mode)",
        )

    return ComputeProfile(
        power_source=power,
        cuda_available=False,
        gpu_name=None,
        device="cpu",
        fp16=False,
        segment_seconds=seg,
        overlap=ov,
        shifts=sh,
        cpu_threads=threads,
        residual_groups=rg,
        reason="No CUDA GPU available — using CPU (same separation settings, low-load threads)",
    )


def apply_cpu_thread_limits(cpu_threads: int) -> None:
    """Apply conservative thread limits to PyTorch for cool, responsive CPU execution."""
    try:
        import torch

        torch.set_num_threads(max(1, int(cpu_threads)))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            # PyTorch only allows setting interop threads before parallel work begins
            pass
    except Exception:
        pass
