'''
Subset selection of spectra for Archetypal Analysis.

AA endmembers are extreme points of the data cloud, but a uniform random
subsample is dominated by the bulk of the distribution and rarely contains the
extremes -- so a small random subset gives poor endmembers while a large one is
slow. The selectors here pick a small subset that preserves the convex hull.

Note on distance: all selectors operate on L2-normalised spectra. On the unit
sphere ||a - b||^2 = 2 - 2*cos(theta), so the spectral angle and the Euclidean
distance induce the *same ordering*. Cosine distance (1 - a.b) is therefore used
throughout -- it is one BLAS call and avoids a pointless arccos.
'''

import numpy as np


# %% preprocessing

def filter_valid_spectra(X, wavelengths=None, swir_thresh=None, pct=(0.5, 99.5)):
    '''
    Drop unusable spectra before selection or fitting.

    The bulk of the cloud/glint rejection is done upstream by the l2_flags mask
    in download_pace.py; this is the residual pass for what those flags miss.

    Parameters
    ----------
    X : (N, L) array
        Flattened spectra, may contain NaN rows (masked pixels).
    wavelengths : (L,) array, optional
        Required if swir_thresh is given.
    swir_thresh : float, optional
        Reject spectra whose reflectance at 1618 nm or 2131 nm exceeds this.
        Water is essentially black in the SWIR, so a non-zero value there means
        thin cloud or haze that CLDICE did not catch. ~0.01 is a sensible value;
        None disables the test.
    pct : (low, high)
        Percentile range of L2 norm to keep, removing cloud shadow (too dark)
        and residual saturation (too bright). None disables.

    Returns
    -------
    keep : (N,) bool array
        True for spectra that passed every test.
    '''
    X = np.asarray(X)

    # only ever compare non-NaN rows, so NaN never reaches a comparison
    keep = ~np.isnan(X).any(axis=1)          # masked / no-data pixels
    keep[keep] &= (X[keep] >= 0).all(axis=1)  # negative retrievals

    if swir_thresh is not None:
        if wavelengths is None:
            raise ValueError('wavelengths is required when swir_thresh is set')
        wavelengths = np.asarray(wavelengths)
        for target in (1618.0, 2131.0):
            band = int(np.argmin(np.abs(wavelengths - target)))
            keep[keep] &= X[keep, band] <= swir_thresh

    if pct is not None:
        norms = np.full(len(X), np.nan)
        norms[keep] = np.linalg.norm(X[keep], axis=1)
        lo, hi = np.nanpercentile(norms, pct)
        keep &= (norms > lo) & (norms < hi)

    return keep


def normalize(X):
    '''L2-normalise each spectrum (row). Returns a new float32 array.'''
    X = np.asarray(X, dtype=np.float32)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return X / norms


# %% selectors

def _farthest_indices(Xn, k, start=None):
    '''
    Farthest-point (Gonzalez / MaxMin) sampling on the unit sphere.

    Each pick maximises the *minimum* cosine distance to everything already
    chosen. Using the minimum rather than a running sum is what prevents the
    classic max-sum failure mode, where many picks pile up in whichever extreme
    corner was reached first because all near-duplicates there score alike.

    O(k*N*L), one gemv per pick.
    '''
    N = Xn.shape[0]
    k = min(k, N)

    if start is None:
        # deterministic seed: the spectrum whose direction is farthest from the
        # mean direction, rather than an arbitrary pixel
        centroid = Xn.mean(axis=0)
        centroid /= np.linalg.norm(centroid)
        start = int(np.argmin(Xn @ centroid))

    selected = np.empty(k, dtype=np.int64)
    selected[0] = start
    min_dist = 1.0 - Xn @ Xn[start]

    for i in range(1, k):
        nxt = int(np.argmax(min_dist))
        selected[i] = nxt
        # running MIN, not a sum -- this is the whole point
        np.minimum(min_dist, 1.0 - Xn @ Xn[nxt], out=min_dist)

    return selected


def _hull_indices(Xn, n_directions, seed=0, chunk=50000):
    '''
    Convex-hull vertices via random-direction extreme points.

    For each of many random unit directions u, the pixel maximising u.y is a
    vertex of the convex hull. This is what AA is looking for, and unlike the
    sequential greedy it is a handful of BLAS gemms.

    The full (N, n_directions) projection is never materialised -- at N ~ 5e5
    and R ~ 4000 that would be ~8 GB -- so rows are streamed in chunks while
    carrying a running argmax per direction.

    Returns
    -------
    idx : unique winning indices, ordered by how many directions each won
    counts : matching win counts (a rough "hull importance"; note a far-flung
        outlier can still win many directions, so this is only a partial
        robustness guard and relies on filter_valid_spectra upstream)
    '''
    N, L = Xn.shape
    rng = np.random.default_rng(seed)

    U = rng.standard_normal((L, n_directions)).astype(np.float32)
    U /= np.linalg.norm(U, axis=0, keepdims=True)

    best_val = np.full(n_directions, -np.inf, dtype=np.float32)
    best_idx = np.zeros(n_directions, dtype=np.int64)

    for start in range(0, N, chunk):
        proj = Xn[start:start + chunk] @ U           # (chunk, n_directions)
        local = proj.argmax(axis=0)
        val = proj[local, np.arange(n_directions)]
        better = val > best_val
        best_val[better] = val[better]
        best_idx[better] = local[better] + start

    idx, counts = np.unique(best_idx, return_counts=True)
    order = np.argsort(-counts)
    return idx[order], counts[order]


def select_spectra(Xn, k, method='hybrid', seed=0, random_frac=0.3,
                   n_directions=None):
    '''
    Pick k spectra from L2-normalised Xn (N, L).

    Methods
    -------
    'random'   uniform baseline -- the current behaviour of run_edaa.py
    'farthest' MaxMin farthest-point sampling; deterministic given Xn
    'hull'     random-direction convex-hull vertices, topped up with 'farthest'
               if too few unique vertices are found
    'hybrid'   (1 - random_frac) from 'farthest' plus random_frac uniform.
               Pure hull coverage omits the interior, which matters because
               EDAA picks its best restart by reconstruction residual over the
               subset -- a hull-only subset makes that criterion unrepresentative.

    Returns
    -------
    (k,) int array of row indices into Xn.
    '''
    N = Xn.shape[0]
    k = min(k, N)
    rng = np.random.default_rng(seed)

    if method == 'random':
        return rng.choice(N, size=k, replace=False)

    if method == 'farthest':
        return _farthest_indices(Xn, k)

    if method == 'hull':
        if n_directions is None:
            n_directions = max(4 * k, 512)
        idx, _ = _hull_indices(Xn, n_directions, seed=seed)
        if len(idx) >= k:
            return idx[:k]
        # not enough distinct vertices -- top up with farthest-point on the rest
        remaining = np.setdiff1d(np.arange(N), idx, assume_unique=False)
        extra = _farthest_indices(Xn[remaining], k - len(idx))
        return np.concatenate([idx, remaining[extra]])

    if method == 'hybrid':
        n_rand = int(round(random_frac * k))
        n_ext = k - n_rand
        ext = _farthest_indices(Xn, n_ext)
        pool = np.setdiff1d(np.arange(N), ext, assume_unique=False)
        rand = rng.choice(pool, size=min(n_rand, len(pool)), replace=False)
        return np.concatenate([ext, rand])

    raise ValueError(f'unknown method {method!r}')


# %% evaluation

def relative_reconstruction_error(Y, E, A):
    '''
    ||Y - E@A||_F / ||Y||_F, with Y (L, N), E (L, p), A (p, N).

    Computed over *all* water pixels, this is the primary measure of whether a
    subset-derived endmember set explains the whole scene. Needs no ground truth.
    '''
    return float(np.linalg.norm(Y - E @ A) / np.linalg.norm(Y))


def match_endmembers(E1, E2):
    '''
    Match the columns of two endmember sets by minimum total spectral angle
    (Hungarian assignment), returning (col_indices_into_E2, sam_per_pair_deg).

    Used to compare endmember sets across seeds or scenes, where AA gives no
    canonical ordering.
    '''
    from scipy.optimize import linear_sum_assignment

    A = E1 / np.linalg.norm(E1, axis=0, keepdims=True)
    B = E2 / np.linalg.norm(E2, axis=0, keepdims=True)
    sam = np.degrees(np.arccos(np.clip(A.T @ B, -1.0, 1.0)))
    rows, cols = linear_sum_assignment(sam)
    return cols, sam[rows, cols]
