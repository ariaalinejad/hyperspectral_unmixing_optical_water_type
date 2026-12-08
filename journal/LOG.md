# Log

Important changes, newest first. Each entry: what, why, where.

## 2026-12-08

- `journal/embedding.py`: UMAP and t-SNE of area-normalized spectra (Bi: 1000 per type, also
  log10 Rrs; GLORIA: all 4528), coloured by Bi type, pyOWT type and Spyrakos k = 13. Figure to
  `output_figures/unmixing_for_owt/journal/embedding_umap_tsne.png`. umap-learn added.
- Phase 3 started: `journal/fit_edaa.py` fits 10 archetypes on L2-normalized Rrs, 400–800 nm on
  the 2 nm Bi grid (GLORIA subsampled), solver M=200, T=50, K1=K2=30. Training sets: Bi
  (10,000 by `select_spectra`), GLORIA (all 4528), both. Every Bi and GLORIA spectrum is unmixed
  with each fit; outputs `data/owt_journal/edaa_{bi,gloria,both}.npz`. CPU only, about 5.5 s per
  restart on GLORIA, so the three fits run as parallel processes.
- GLORIA IDs are now saved as strings (`to_numpy(str)`) so the npz files load without pickle;
  `baselines_gloria.npz` converted in place rather than re-run.
- Phase 2: `journal/spyrakos.py` (area normalization, 25 cubic B-splines, k-means on spline
  coefficients with 50 starts, gap statistic) and `journal/baselines.py` (pyOWT and Spyrakos on
  GLORIA and Bi data). Outputs: `data/owt_journal/baselines_gloria.npz`, `baselines_bi.npz`,
  `gap_statistic_gloria.npz`. scikit-learn added as a dependency.
- Gap statistic (500 references, about 1 h) rose monotonically over k = 2–20 on GLORIA, so k is
  fixed in `config.spyrakos_k` = [13, 10] and the gap run is off by default (`run_gap_statistic`).
- Spyrakos et al. 2018 read (`references/`). It has no supporting
  information and the 13 OWT mean spectra are only shown as plots, so the scheme is
  re-implemented on GLORIA from the method description (now in PLAN.md).

## 2026-12-07 (Phase 1)

- Added RQ2 on OWT stability under removed/added training data; former RQ2 and RQ3 are now RQ3 and RQ4.
- Decisions: L2-normalized Rrs, 400–800 nm, 10 archetypes to start (see PLAN.md).
- `journal/config.py`, `journal/download_bi.py`: Bi & Hieronymi training data from Zenodo to
  `data/bi_owt/`, checked by md5.
- pyOWT added as a git submodule at `external/pyOWT`, pinned to commit fabe9cd. Why: its
  `package_data = ['data/*']` leaves out `data/v01/` and `data/v02/`, so a normal install fails
  to find `OWT_centroids.nc`. Editable install of pyOWT is blocked by our
  `setuptools<60` build constraint (needed to build spams), so the submodule is put on the path
  through hatchling `dev-mode-dirs` in `pyproject.toml`. pandas and pyyaml added as dependencies.
  Check: pyOWT demo classifies all 10 demo spectra to their true type.
- `pyowt/data/v01/OWT_mean_spec.csv` holds Bi's mean, sd and percentile spectra per OWT,
  raw and area-normalized, 400–900 nm at 2 nm.
- GLORIA copied to `data/GLORIA/` (from the DT8122 course repo); `journal/gloria.py` is a slimmer
  version of that loader. 7572 spectra, 5793 pass QC; complete over 400–800 nm: 4528
  (400–700: 5719, 400–750: 5377). 357 of the 4528 have negative Rrs somewhere.
- Bi data downloaded (md5 ok). Holds Rrs, IOPs (aw, aph, ad, agp, bw, bp, bbp) and the
  simulation inputs Chl, ISM, ag440 (ISM/ag440 missing for 2500 each of types 1 and 2, the
  two-term simulations). Validated against pyOWT (see PLAN.md key results).

## 2026-12-07

- Restructured the repo into `common/` (shared: `edaa.py`, `spectra_selection.py`), `poster/`
  (poster pipeline and its `endmembers.npz`) and `journal/`. Why: keep the poster reproducible
  while developing the journal work cleanly.
- Tagged the last poster commit as `poster-v1`. `poster/endmembers.npz` (9 Baltic PACE scenes,
  2025-02-05 to 2025-10-18) is now committed, as it was git-ignored before.
- `common/spectra_selection.py` no longer imports `config`; `band_range` defaults to `None`.
  All poster calls already passed it explicitly, so poster behavior is unchanged.
- `pyproject.toml`: the project is now an installable package (hatchling, `packages = ["common"]`)
  so `common` imports from any folder. Installed with `uv sync --inexact`.
- Read Bi & Hieronymi 2024: their OWTs are knowledge-driven and simulated, not clustered;
  assignment by Mahalanobis distance on AVW, A_BC and NDI. Plan updated accordingly.
