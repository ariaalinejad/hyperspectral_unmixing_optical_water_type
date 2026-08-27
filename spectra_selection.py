'''
Subset selection of spectra for Archetypal Analysis.

AA endmembers are extreme points of the data cloud, but a uniform random
subsample is dominated by the bulk of the distribution and rarely contains the
extremes -- so a small random subset gives poor endmembers while a large one is
slow. select_spectra() picks a small subset that covers the extremes while
keeping enough interior density to stay representative.

Note on distance: selection operates on L2-normalised spectra. On the unit
sphere ||a - b||^2 = 2 - 2*cos(theta), so the spectral angle and the Euclidean
distance induce the *same ordering*. Cosine distance (1 - a.b) is therefore used
throughout -- it is one BLAS call and avoids a pointless arccos.
'''

import numpy as np


# %% preprocessing

def band_mask(wavelengths, band_range=(400.0, 700.0)):
    """
    Boolean mask over bands, keeping band_range inclusive. None keeps everything.

    Defaults to 400-700 nm because that is where the water-constituent signal
    lives. Outside it the retrievals are mostly noise: on PACE AOP Rrs, 40% of
    spectra go negative at 346 nm and 45% at 719 nm, against <1% at 442 nm.
    """
    wavelengths = np.asarray(wavelengths)
    if band_range is None:
        return np.ones(len(wavelengths), dtype=bool)
    lo, hi = band_range
    return (wavelengths >= lo) & (wavelengths <= hi)


def filter_valid_spectra(X, wavelengths=None, swir_thresh=None, pct=(0.5, 99.5),
                         band_range=(400.0, 700.0)):
    '''
    Drop unusable spectra before selection or fitting.

    The bulk of the cloud/glint rejection is done upstream by the l2_flags mask
    in download_pace.py; this is the residual pass for what those flags miss.

    Validity is judged only over `band_range`, not the full spectrum. Retrieval
    noise outside the visible would otherwise dominate the verdict -- testing
    non-negativity across all 172 AOP bands rejects 57% of otherwise good water
    spectra purely on UV and red-edge noise, against 15% when judged on 400-700 nm.

    Parameters
    ----------
    X : (N, L) array
        Flattened spectra, may contain NaN rows (masked pixels).
    wavelengths : (L,) array, optional
        Required if swir_thresh or band_range is given.
    swir_thresh : float, optional
        Reject spectra whose reflectance at 1618 nm or 2131 nm exceeds this.
        Water is essentially black in the SWIR, so a non-zero value there means
        thin cloud or haze that CLDICE did not catch. ~0.01 is sensible for
        SFREFL `rhos`; None disables the test, and it must be None for AOP `Rrs`,
        which stops at 719 nm and has no SWIR bands to test.
    pct : (low, high)
        Percentile range of L2 norm to keep, removing cloud shadow (too dark)
        and residual saturation (too bright). None disables.
    band_range : (low_nm, high_nm), optional
        Bands over which validity is judged. None judges on the full spectrum.

    Returns
    -------
    keep : (N,) bool array
        True for spectra that passed every test.
    '''
    X = np.asarray(X)

    if band_range is None:
        bands = np.ones(X.shape[1], dtype=bool)
    else:
        if wavelengths is None:
            raise ValueError('wavelengths is required when band_range is set')
        bands = band_mask(wavelengths, band_range)

    # only ever compare non-NaN rows, so NaN never reaches a comparison
    keep = ~np.isnan(X[:, bands]).any(axis=1)          # masked / no-data pixels
    keep[keep] &= (X[np.ix_(keep, bands)] >= 0).all(axis=1)  # negative retrievals

    if swir_thresh is not None:
        if wavelengths is None:
            raise ValueError('wavelengths is required when swir_thresh is set')
        wavelengths = np.asarray(wavelengths)
        for target in (1618.0, 2131.0):
            band = int(np.argmin(np.abs(wavelengths - target)))
            keep[keep] &= X[keep, band] <= swir_thresh

    if pct is not None:
        norms = np.full(len(X), np.nan)
        norms[keep] = np.linalg.norm(X[np.ix_(keep, bands)], axis=1)
        lo, hi = np.nanpercentile(norms, pct)
        keep &= (norms > lo) & (norms < hi)

    return keep


def normalize(X):
    '''L2-normalise each spectrum (row). Returns a new float32 array.'''
    X = np.asarray(X, dtype=np.float32)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return X / norms


# %% selection

def _farthest_indices(Xn, k, start=None):
    '''
    Farthest-point (Gonzalez / MaxMin) sampling on the unit sphere.

    Each pick maximises the *minimum* cosine distance to everything already chosen.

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


def select_spectra(Xn, k, seed=0, random_frac=0.3):
    '''
    Pick k spectra from L2-normalised Xn (N, L).

    (1 - random_frac)*k spectra come from farthest-point sampling and the
    remaining random_frac*k are drawn uniformly. The random part matters: pure
    extreme-point coverage omits the interior, and EDAA picks its best restart
    by reconstruction residual over the subset, so a hull-only subset makes that
    criterion unrepresentative of the scene.

    Returns
    -------
    (k,) int array of row indices into Xn.
    '''
    N = Xn.shape[0]
    k = min(k, N)
    rng = np.random.default_rng(seed)

    n_rand = int(round(random_frac * k))
    ext = _farthest_indices(Xn, k - n_rand)
    pool = np.setdiff1d(np.arange(N), ext, assume_unique=False)
    rand = rng.choice(pool, size=min(n_rand, len(pool)), replace=False)
    return np.concatenate([ext, rand])
