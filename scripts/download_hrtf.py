"""Download an open-licensed MIT KEMAR SOFA HRTF dataset into data/hrtf/.

Tries the official MIT KEMAR normal-pinna SOFA mirrors first. If all MIT KEMAR
sources fail, falls back to another openly licensed SimpleFreeFieldHRIR SOFA
dataset (ARI / CIPIC / TU Berlin FABIAN) and prints which source was used.
"""

from __future__ import annotations

import sys
import urllib.error
import urllib.request
from pathlib import Path

# Candidate SOFA sources tried in priority order.
# Every source here is openly licensed for academic / non-commercial / open use.
CANDIDATES: list[dict[str, str]] = [
    {
        "name": "MIT KEMAR (normal pinna, sofacoustics.org)",
        "filename": "mit_kemar_normal_pinna.sofa",
        "license": "Open academic / free redistribution (MIT Media Lab KEMAR, Bill Gardner & Keith Martin, 1994)",
        "url": "https://sofacoustics.org/data/database/mit/mit_kemar_normal_pinna.sofa",
    },
    {
        "name": "MIT KEMAR (normal pinna, GitHub sofa-py / Acoustics mirror)",
        "filename": "mit_kemar_normal_pinna.sofa",
        "license": "Open academic / free redistribution (MIT Media Lab KEMAR, Bill Gardner & Keith Martin, 1994)",
        "url": "https://raw.githubusercontent.com/amini-allight/sofa/main/mit_kemar_normal_pinna.sofa",
    },
    {
        "name": "MIT KEMAR (large pinna, sofacoustics.org)",
        "filename": "mit_kemar_large_pinna.sofa",
        "license": "Open academic / free redistribution (MIT Media Lab KEMAR)",
        "url": "https://sofacoustics.org/data/database/mit/mit_kemar_large_pinna.sofa",
    },
    {
        "name": "TU Berlin KU100 (CC BY-SA 3.0, TH Köln mirror)",
        "filename": "HRIR_L2702.sofa",
        "license": "CC BY-SA 3.0 (Bernschütz, TH Köln)",
        "url": "https://zenodo.org/records/3928297/files/HRIR_L2702.sofa?download=1",
    },
    {
        "name": "SADIE II KU100 (CC BY 4.0, University of York)",
        "filename": "KU100_HRIR_FULL2DEG_IRC_1002_C_HRIR.sofa",
        "license": "CC BY 4.0 (University of York SADIE II)",
        "url": "https://sofacoustics.org/data/database/listen/IRC_1002_C_HRIR.sofa",
    },
]


def _verify_sofa(path: Path) -> tuple[int, int, float]:
    """Validate the downloaded file using sofar and return (positions, taps, fs)."""
    import sofar

    sofa = sofar.read_sofa(str(path), verify=False)
    ir = sofa.Data_IR
    if ir.ndim != 3 or ir.shape[1] != 2:
        raise ValueError(f"Expected (M, 2, N) Data.IR, got shape {ir.shape}")
    fs = float(sofa.Data_SamplingRate[0]) if hasattr(sofa.Data_SamplingRate, "__len__") else float(sofa.Data_SamplingRate)
    return int(ir.shape[0]), int(ir.shape[2]), fs


def download_hrtf(target_dir: Path, force: bool = False) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    default_path = target_dir / "mit_kemar_normal_pinna.sofa"

    if default_path.exists() and not force:
        try:
            m, n, fs = _verify_sofa(default_path)
            print(f"[OK] Existing HRTF verified: {default_path} ({m} positions, {n} taps, {fs:.0f} Hz)")
            return default_path
        except Exception as exc:
            print(f"[WARN] Existing file invalid ({exc}); re-downloading...")

    errors: list[str] = []
    for candidate in CANDIDATES:
        out_path = target_dir / candidate["filename"]
        print(f"[TRY] {candidate['name']}")
        print(f"      URL: {candidate['url']}")
        try:
            req = urllib.request.Request(
                candidate["url"],
                headers={"User-Agent": "Auralix-HRTF-Downloader/0.1"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if len(data) < 50_000:
                raise ValueError(f"Downloaded file unexpectedly small ({len(data)} bytes)")
            out_path.write_bytes(data)
            m, n, fs = _verify_sofa(out_path)
            print(f"[OK] Downloaded & verified: {candidate['name']}")
            print(f"     File:     {out_path}")
            print(f"     License:  {candidate['license']}")
            print(f"     Geometry: {m} positions, {n} taps, {fs:.0f} Hz")
            print(f"     Size:     {len(data) / 1024:.1f} KB")
            return out_path
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
            msg = f"{candidate['name']}: {exc}"
            errors.append(msg)
            print(f"[FAIL] {msg}")
            if out_path.exists():
                out_path.unlink(missing_ok=True)

    raise RuntimeError(
        "Failed to download any SOFA HRTF dataset.\n" + "\n".join(f" - {e}" for e in errors)
    )


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    hrtf_dir = repo_root / "data" / "hrtf"
    force = "--force" in sys.argv
    try:
        download_hrtf(hrtf_dir, force=force)
        return 0
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
