'''
Physical interpretation of the EDAA archetypes.

Archetypal analysis on Rrs returns optical water *types*, not constituent
spectra, and it cannot do otherwise: reflectance is a nonlinear function of
concentration (roughly b_b / (a + b_b)), whereas mixing is linear in the
inherent optical properties, a = a_w + a_ph + a_dg and b_b = b_bw + b_bp. So an
archetype will never look like a CDOM exponential no matter how the solver is
tuned.

What we can do is say what each archetype is *made of*, by unmixing a scene and
asking which retrieved IOP its abundance map tracks. NASA publishes those
retrievals in PACE_OCI_L2_IOP at the same granule timestamps as the AOP Rrs, so
every archetype can be labelled against co-located aph (phytoplankton
absorption), adg (CDOM + detritus) and bbp (particle backscatter, the sediment
proxy) without any extra assumptions.

Run directly to produce the labelled report.
'''

# %% imports
import os

import numpy as np
import xarray as xr
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

from edaa import BlindEDAA
from spectra_selection import (band_mask, filter_valid_spectra, normalize,
                               select_spectra)

# %% configuration

target = 'baltic_sea'
base_path = '/home/ariaa/smallSatLab/data/PACE'

aop_path = os.path.join(base_path, f'{target}_owt_dataset', 'AOP')
iop_path = os.path.join(base_path, f'{target}_owt_dataset', 'IOP')

n_components = 5
num_pixels_per_scene = 5000
selection_seed = 42
band_range = (400.0, 700.0)

# wavelength the IOP retrievals are sampled at. 443 nm is the conventional
# reference: near the chlorophyll Soret band and where CDOM absorption is still
# strong enough to separate from water.
iop_wavelength = 443.0

# pixels subsampled per scene when correlating abundances against IOPs -- the
# full scene is millions of pixels and Spearman on all of them buys nothing
n_correlation_samples = 200_000

# scenes with fewer usable spectra than this are skipped -- must match
# run_edaa.py, since the archetypes have to be fit on the same scenes
min_usable_spectra = 1000


# %% endmember comparison

def match_endmembers(E1, E2):
    '''
    Match the columns of two endmember sets by minimum total spectral angle
    (Hungarian assignment), returning (col_indices_into_E2, sam_per_pair_deg).

    AA gives no canonical ordering, so endmember sets from different scenes or
    seeds cannot be compared column by column without this.
    '''
    A = E1 / np.linalg.norm(E1, axis=0, keepdims=True)
    B = E2 / np.linalg.norm(E2, axis=0, keepdims=True)
    sam = np.degrees(np.arccos(np.clip(A.T @ B, -1.0, 1.0)))
    rows, cols = linear_sum_assignment(sam)
    return cols, sam[rows, cols]


def shape_report(E, wavelengths):
    '''
    Per-endmember band-ratio diagnostics, as a list of dicts.

    Rrs(443)/Rrs(555) is the standard clear-water index -- high for blue
    oligotrophic water, falling as chlorophyll and sediment green the water.
    Rrs(670)/Rrs(555) picks out water that stays bright in the red, which means
    suspended sediment or a heavy bloom.
    '''
    i443, i555, i670 = (int(np.argmin(np.abs(wavelengths - t)))
                        for t in (443.0, 555.0, 670.0))
    out = []
    for k in range(E.shape[1]):
        e = E[:, k]
        blue_green = float(e[i443] / e[i555]) if e[i555] > 0 else np.inf
        red_green = float(e[i670] / e[i555]) if e[i555] > 0 else np.inf
        out.append({
            'component': k,
            'peak_nm': float(wavelengths[int(np.argmax(e))]),
            'Rrs443/555': blue_green,
            'Rrs670/555': red_green,
        })
    return out


# %% IOP labelling

def iop_at(iop_file, wavelength=iop_wavelength):
    '''
    Read the IOP retrievals as a dict of flat (n_pixels,) arrays.

    The product is not uniform in shape: `aph` is hyperspectral (17 bands) and is
    sampled at the nearest band to `wavelength`, while CDOM+detritus absorption
    and particle backscatter are published as single values at 442 nm
    (`adg_442`, `bbp_442`) alongside their spectral slopes. Anything absent is
    skipped, so a change in the variable set gives a smaller report rather than
    an exception.
    '''
    ds = xr.open_dataset(iop_file)

    maps, sampled_nm = {}, None
    if 'aph' in ds.data_vars and ds['aph'].ndim == 3:
        wavelengths = ds['wavelength_3d'].values
        band = int(np.argmin(np.abs(wavelengths - wavelength)))
        sampled_nm = float(wavelengths[band])
        maps['aph'] = ds['aph'].values[:, :, band].ravel()

    for key, name in (('adg', 'adg_442'), ('bbp', 'bbp_442')):
        if name in ds.data_vars:
            maps[key] = ds[name].values.ravel()

    if not maps:
        print(f'[WARN] - no IOP variables in {os.path.basename(iop_file)}; '
              f'available: {list(ds.data_vars)}')
    return maps, sampled_nm


def correlate_abundances_with_iop(abundances, valid_indices, iop_maps, rng):
    '''
    Spearman correlation of each archetype's abundance against each IOP.

    Rank correlation rather than Pearson because the abundance-to-concentration
    relationship is monotonic but not linear -- we only care which constituent an
    archetype tracks, not the functional form.

    Parameters
    ----------
    abundances : (p, n_valid) array
    valid_indices : (n_valid,) int array of flat pixel indices
    iop_maps : dict of name -> (n_pixels,) flat array
    rng : numpy Generator

    Returns
    -------
    dict of name -> (p,) correlation array
    '''
    n = len(valid_indices)
    take = (rng.choice(n, size=n_correlation_samples, replace=False)
            if n > n_correlation_samples else np.arange(n))
    idx = valid_indices[take]

    out = {}
    for name, flat in iop_maps.items():
        values = flat[idx]
        good = np.isfinite(values)
        if good.sum() < 1000:
            continue
        out[name] = np.array([
            spearmanr(abundances[k, take][good], values[good]).statistic
            for k in range(abundances.shape[0])
        ])
    return out


def label_from_correlations(correlations, shapes, threshold=0.3):
    '''
    Name each archetype from the IOP it tracks most strongly, falling back to its
    band-ratio shape when nothing correlates.

    A component that correlates with no IOP is a sign that n_components is set
    higher than the scene supports -- it is describing noise, not a water type.
    '''
    readable = {'aph': 'phytoplankton (chl-a)',
                'adg': 'CDOM + detritus',
                'bbp': 'suspended particles (TSS)'}
    labels = []
    for k, shape in enumerate(shapes):
        ranked = sorted(((name, r[k]) for name, r in correlations.items()),
                        key=lambda item: -abs(item[1]))
        best, best_r = ranked[0] if ranked else (None, 0.0)

        # a component that tracks several constituents at once is not any one of
        # them -- that is turbid water, where everything covaries
        mixed = [n for n, r in ranked if r >= threshold]
        if len(mixed) >= 3 and shape['Rrs670/555'] > 0.35:
            labels.append('turbid -- all constituents high '
                          + '(' + ', '.join(f'{n} {dict(ranked)[n]:+.2f}'
                                            for n in mixed) + ')')
        elif best is not None and abs(best_r) >= threshold:
            direction = 'high' if best_r > 0 else 'low'
            labels.append(f'{direction} {readable[best]} (rho={best_r:+.2f})')
        elif shape['Rrs443/555'] > 3:
            labels.append('oligotrophic blue (no IOP correlation)')
        else:
            labels.append('unassigned -- likely surplus component')
    return labels


# %% fitting

def scene_spectra(filepath, spectra_var='Rrs'):
    '''
    Load one scene as (usable_spectra, keep_mask, wavelengths, scene_shape).

    `usable_spectra` is already restricted to `band_range` but NOT normalised,
    so callers can choose. `keep_mask` indexes the flattened scene, which is what
    scatters results back to their pixels.
    '''
    ds = xr.open_dataset(filepath)
    wavelengths = ds['wavelength_3d'].values
    shape = ds[spectra_var].shape[:2]
    flat = ds[spectra_var].values.reshape(-1, len(wavelengths))
    keep = filter_valid_spectra(flat, wavelengths=wavelengths,
                                swir_thresh=None, band_range=band_range)
    bands = band_mask(wavelengths, band_range)
    return flat[keep][:, bands], keep, wavelengths[bands], shape


def fit_archetypes(scenes=None, verbose=True):
    '''
    Fit EDAA archetypes on a pooled training subset drawn from every usable scene.

    Mirrors what run_edaa.py does, so the archetypes reported here are the same
    ones it maps. Returns (model, endmembers, wavelengths, used_scenes).
    '''
    if scenes is None:
        scenes = sorted(f for f in os.listdir(aop_path) if f.endswith('_water.nc'))
    if not scenes:
        raise SystemExit(f'no scenes in {aop_path}')

    training, wavelengths, used = [], None, []
    for filename in scenes:
        usable, keep, scene_wavelengths, _ = scene_spectra(
            os.path.join(aop_path, filename))
        if len(usable) < min_usable_spectra:
            if verbose:
                print(f'  {filename[:32]}  skipped, only {len(usable)} usable spectra')
            continue
        selected = select_spectra(normalize(usable), num_pixels_per_scene,
                                  seed=selection_seed)
        training.append(usable[selected])
        used.append(filename)
        if wavelengths is None:
            wavelengths = scene_wavelengths
        if verbose:
            print(f'  {filename[:32]}  {keep.sum():>8} usable -> {len(selected)}')

    Y = normalize(np.concatenate(training)).T
    model = BlindEDAA(M=10, T=30, K1=10, K2=10, AA_init=True)
    endmembers, _ = model.solve(Y=Y, p=n_components)
    return model, endmembers, wavelengths, used


# %% main

def main():
    scenes = sorted(f for f in os.listdir(aop_path) if f.endswith('_water.nc'))
    print(f'[INFO] - {len(scenes)} AOP scenes')

    model, endmembers, wavelengths, _ = fit_archetypes(scenes)
    shapes = shape_report(endmembers, wavelengths)

    # ---- correlate abundances against the matched IOP retrievals ----
    rng = np.random.default_rng(0)
    accumulated = {}
    n_matched = 0
    for filename in scenes:
        # AOP and IOP granules share the timestamp, differing only in the suite
        stem = filename.split('.L2.')[0]
        matches = [f for f in os.listdir(iop_path)
                   if f.startswith(stem) and f.endswith('_water.nc')] \
            if os.path.isdir(iop_path) else []
        if not matches:
            continue

        usable, keep, _, _ = scene_spectra(os.path.join(aop_path, filename))
        valid_indices = np.where(keep)[0]
        abundances = model.transform(normalize(usable).T, endmembers)

        iop_maps, actual_nm = iop_at(os.path.join(iop_path, matches[0]))
        if not iop_maps:
            continue
        correlations = correlate_abundances_with_iop(
            abundances, valid_indices, iop_maps, rng)
        if not correlations:
            # scene had no usable water pixels, so nothing was correlated
            continue
        for name, r in correlations.items():
            accumulated.setdefault(name, []).append(r)
        n_matched += 1
        where = f'aph at {actual_nm:.0f} nm, adg/bbp at 442 nm' if actual_nm else '442 nm'
        print(f'  correlated {stem} against IOP ({where})')

    mean_correlations = {k: np.mean(v, axis=0) for k, v in accumulated.items()}

    # ---- report ----
    print(f'\n{"="*94}')
    print(f'{n_components} archetypes, {len(training)} scenes, '
          f'{n_matched} with matched IOP retrievals')
    print('=' * 94)
    header = f'{"comp":>5}{"peak nm":>9}{"443/555":>9}{"670/555":>9}'
    for name in ('aph', 'adg', 'bbp'):
        header += f'{"rho " + name:>10}'
    print(header + '   label')
    print('-' * 94)

    labels = label_from_correlations(mean_correlations, shapes)
    for k, shape in enumerate(shapes):
        row = (f'{k:>5}{shape["peak_nm"]:>9.0f}'
               f'{shape["Rrs443/555"]:>9.2f}{shape["Rrs670/555"]:>9.2f}')
        for name in ('aph', 'adg', 'bbp'):
            row += (f'{mean_correlations[name][k]:>10.2f}'
                    if name in mean_correlations else f'{"-":>10}')
        print(f'{row}   {labels[k]}')
    print('-' * 94)
    if not mean_correlations:
        print('no IOP scenes matched -- labels fall back to band-ratio shape only')
    print('rho is Spearman correlation of abundance against the IOP, '
          'averaged over scenes')

    return endmembers, wavelengths, mean_correlations, labels


if __name__ == '__main__':
    main()
