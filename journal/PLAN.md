# Unmixing for optical water types: journal plan

Target: Limnology and Oceanography: Methods. Authors as on the poster (Alinejad, Vishnu, Garrett).

## Story

OWT schemes describe each spectrum through a few features or a nearest centroid, and assign it
to a class. Unmixing (EDAA) describes each spectrum as a convex mixture of archetypes that are
themselves measured spectra; it uses the full spectrum, gives continuous abundances, and
reconstructs the spectrum, so every sample gets a residual. We compare against two established
schemes on their own data, then show the method on hyperspectral satellites.

## Research questions

- **RQ1** Trained on the same data, how do unmixing-derived OWTs compare to established schemes
  (Bi & Hieronymi 2024, Spyrakos et al. 2018)?
  1. Correspondence: spectral angle archetypes vs OWT mean spectra; mean abundance per class;
     adjusted mutual information of dominant archetype vs class.
  2. Physical anchoring (main metric): WQP variance explained by memberships vs abundances
     (GLORIA in-situ WQPs; Bi simulation inputs [Chl], [ISM], a_g(440) and IOPs, all stored).
  3. Application: Chl-a algorithm blending by membership vs abundance, held-out GLORIA.
- **RQ2** How stable are the OWTs of each method when training data is removed or added?
  - Subsampling: refit on repeated random subsets (e.g. 50% and 80%, 10 repeats each).
  - Leave-one-dataset-out on GLORIA (`Dataset_ID`), and adding the Bi simulated data to GLORIA:
    the realistic case of a new region or campaign entering the training set.
  - Metrics: type spectra matched across refits (Hungarian assignment on spectral angle),
    mean spectral angle to the full-data fit; adjusted Rand index of dominant types on a fixed
    evaluation set; how much memberships/abundances change per sample.
  - Methods: EDAA, Spyrakos-style k-means (also over random initializations), and Bi-style
    Mahalanobis refitted from subsamples. Bi's types are defined by simulation, so its
    definitions are fixed by design; only its means/covariances can vary.
  - Expected risk: archetypes are extreme points, so adding or removing a few extreme samples
    may move them more than k-means centroids. Worth showing either way.
- **RQ3** What do reconstruction and residuals add?
  - How well the types explain unseen data, as a counterpart to Bi's classifiable rate
    P(u_tot > 0.1); clustering baselines reconstructed as membership-weighted centroids.
  - Novel/unknown types (leave-one-type-out on Bi data; phycocyanin near 620 nm).
  - Sensor or atmospheric correction artifacts.
- **RQ4** Transfer to PACE and HYPSO, compared with pyOWT (and Spyrakos) on the same scenes.

## Anchors and data

| | Bi & Hieronymi 2024 | Spyrakos et al. 2018 | GLORIA |
|---|---|---|---|
| Types | 10, knowledge-driven (1, 2, 3a, 3b, 4a, 4b, 5a, 5b, 6, 7) | 13 inland (12 k-means + 1 outlier group I13), 9 coastal; Rrs 400–800 nm, 1 nm, divided by its trapezoid area, fitted with 25 cubic B-splines (knots ~30 nm 400–500, ~15 nm 500–750, one interval 750–800); k-means on the spline coefficients, 50 starts, k by gap statistic | in-situ, 7572 Rrs (4528 QC-passed and complete 400–800 nm), Chl-a, TSS, aCDOM, SD |
| Assignment | Mahalanobis on AVW (400–800), A_BC, NDI(560,665); u_k = 1 - F(chi2) | L2 distance to cluster means scaled to 0–1; for satellites the Moore et al. 2014 / OC-CCI membership | |
| Data | simulated, 10 × 10,000, 400–900 nm at 2 nm, Zenodo 10.5281/zenodo.12803329 | LIMNADES (not public); no supporting information; mean spectra only as plots (Fig. 4) | `data/GLORIA/` |
| Code | pyOWT (GPL-3.0) submodule `external/pyOWT`; mean spectra in `pyowt/data/v01/OWT_mean_spec.csv`; supports PACE-OCI, not HYPSO | re-implement | `gloria.py` loader |

Bi's in-situ test set (N = 2411): PACE (Casey et al. 2020), HYPERMAQ, GLORIA, C22. Check which
of the others are public.

## Decisions

- Fit on L2-normalized Rrs (shape only) to start; revisit magnitude after first results.
- Spectral range 400–800 nm (709 nm peak separates Bi 5a/5b).
- 10 archetypes to start, matching Bi's 10 types.

## Open decisions

- Whether to add magnitude (raw Rrs, or the norm as an extra variable).
- Range for PACE, whose Rrs is noisy above ~700 nm.
- Spyrakos re-implementation choices not given in the paper: membership as per-spectrum
  min–max scaled L2 distance; outlier group I13 left out; gap references uniform in the
  principal-axis box.

## Status

- [x] Phase 0: repo restructured (`common/`, `poster/`, `journal/`), poster tagged `poster-v1`
- [x] Phase 1: data (Bi Zenodo, GLORIA, pyOWT); Spyrakos has no supplement, re-implement on GLORIA
- [x] Phase 2: baselines (`baselines.py`, `spyrakos.py`; results in `data/owt_journal/`)
- [ ] Phase 3 (running): EDAA fits (Bi, GLORIA, both; final solver M=200, T=50, K1=K2=30; seeds)
- [ ] Phase 4: RQ1 and RQ2 (comparison, stability)
- [ ] Phase 5: RQ3 (residuals)
- [ ] Phase 6: RQ4 (satellites)
- [ ] Phase 7: writing (`journal/paper/`, `journal/paper_style.py`)

## Key results for the paper

- Bi simulated data: 10 types × 10,000, half "specific" and half "global" simulations; per-type
  means equal pyOWT's `OWT_mean_spec.csv`. pyOWT's dominant type matches the true type for
  78.2% of a random 5000 (confusion mostly between neighbors: 1/2, 3a/3b, 4a/4b, 4a/6/7);
  classifiable rate P(u_tot > 0.1) = 97.5%. Baseline for EDAA's dominant-archetype agreement.
  On all 100,000 (400–800 nm): 78.7%, ARI 0.606, P(u_tot > 0.1) = 97.5%.
- Spyrakos-style k-means on the Bi data (k = 10): ARI with the true types 0.358. Area
  normalization removes magnitude, and Bi's a/b pairs (3a/3b, 4a/4b, 5a/5b) differ mainly in
  brightness; the same limitation applies to EDAA on normalized Rrs.
- GLORIA (4528 spectra, 400–800 nm), pyOWT: P(u_tot > 0.1) = 95.8%; dominated by 4a (1455),
  4b (1176), 5a (676), 3a (442); only 6 in type 1 and 46 in type 2.
- GLORIA, Spyrakos gap statistic: rises monotonically over k = 2–20, so no natural number of
  clusters; supports describing water types as a continuum (unmixing) rather than clusters.
  k fixed to 13 (published) and 10 (matched). Agreement with pyOWT is low: ARI 0.170 (k = 13),
  0.204 (k = 10).
