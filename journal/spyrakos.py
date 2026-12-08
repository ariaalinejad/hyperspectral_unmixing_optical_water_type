'''
Re-implementation of the OWT clustering of Spyrakos et al. (2018): area-normalized Rrs,
smoothed by cubic B-splines, k-means on the spline coefficients, k chosen by the gap statistic.
'''

import numpy as np
from scipy.interpolate import BSpline
from sklearn.cluster import KMeans

import config


def area_normalize(rrs, wavelengths):
    return rrs / np.trapz(rrs, wavelengths, axis=1)[:, None]


def spline_basis(wavelengths, knots=config.spline_knots, degree=3):
    '''(n_wavelengths, 25) design matrix of the cubic B-spline basis.'''
    lo, hi = wavelengths[0], wavelengths[-1]
    t = np.concatenate([[lo] * (degree + 1), knots, [hi] * (degree + 1)])
    return BSpline.design_matrix(wavelengths, t, degree).toarray()


def spline_coefficients(rrs, wavelengths):
    '''Least-squares spline fit of every area-normalized spectrum.'''
    basis = spline_basis(wavelengths)
    coefficients, *_ = np.linalg.lstsq(basis, area_normalize(rrs, wavelengths).T, rcond=None)
    return coefficients.T, basis


def fit_kmeans(coefficients, k, n_init=config.kmeans_starts, seed=config.random_seed):
    return KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(coefficients)


def gap_statistic(coefficients, k_range=config.gap_k_range, n_refs=config.gap_references,
                  seed=config.random_seed):
    '''Tibshirani et al. (2001), with references drawn uniformly in the principal-axis box.'''
    rng = np.random.default_rng(seed)
    centered = coefficients - coefficients.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    projected = centered @ vt.T
    lo, hi = projected.min(axis=0), projected.max(axis=0)

    gaps, errors = [], []
    for k in k_range:
        log_w = np.log(fit_kmeans(coefficients, k).inertia_)
        log_w_refs = [np.log(KMeans(n_clusters=k, n_init=1, random_state=i)
                             .fit(rng.uniform(lo, hi, projected.shape) @ vt).inertia_)
                      for i in range(n_refs)]
        gaps.append(np.mean(log_w_refs) - log_w)
        errors.append(np.std(log_w_refs) * np.sqrt(1 + 1 / n_refs))
        print(f'  k={k:>2}  gap={gaps[-1]:.4f}  s={errors[-1]:.4f}')

    gaps, errors = np.array(gaps), np.array(errors)
    k_values = np.array(list(k_range))
    first = np.flatnonzero(gaps[:-1] >= gaps[1:] - errors[1:])
    best = k_values[first[0]] if len(first) else k_values[np.argmax(gaps)]
    return best, k_values, gaps, errors


def membership(coefficients, centers, basis):
    '''L2 distance between smoothed curves and cluster means, scaled to 0-1 per spectrum (1 = closest).'''
    curves, mean_curves = coefficients @ basis.T, centers @ basis.T
    distance = np.linalg.norm(curves[:, None, :] - mean_curves[None, :, :], axis=2)
    low, high = distance.min(axis=1, keepdims=True), distance.max(axis=1, keepdims=True)
    return 1 - (distance - low) / (high - low)
