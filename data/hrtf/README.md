# HRTF Datasets (`data/hrtf/`)

Run `python scripts/download_hrtf.py` to download and verify the default open-licensed SOFA dataset.

Primary target:
- **MIT KEMAR (`mit_kemar_normal_pinna.sofa`)** — Bill Gardner & Keith Martin (1994), MIT Media Lab, openly available for academic and non-commercial redistribution via the SOFA Acoustics repository (`sofacoustics.org`).

If MIT KEMAR mirrors are unavailable, `scripts/download_hrtf.py` falls back to another openly licensed `SimpleFreeFieldHRIR` SOFA file (e.g., TH Köln KU100 CC BY-SA 3.0 or IRCAM/SADIE II CC BY 4.0) and prints which file and license were downloaded.
