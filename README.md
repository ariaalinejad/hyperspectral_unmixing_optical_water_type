# Using Hyperspectral Unmixing for Optical Water Type (OWT) Estimation

Entropic Descent Archetypal Analysis (EDAA) is used to unmix water reflectance spectra; the
endmembers (archetypes) are analyzed and used as optical water types.

- `common/`: shared code (EDAA, spectra selection), installed as a package by `uv sync`.
- `poster/`: pipeline for the poster on PACE Baltic Sea scenes (exact poster code: tag `poster-v1`).
- `journal/`: journal paper comparing unmixing with established OWT schemes; see `journal/PLAN.md`.
