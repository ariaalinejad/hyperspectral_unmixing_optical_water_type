'''
Phase 2: baseline OWT labels from Bi & Hieronymi (2024, pyOWT) and Spyrakos et al. (2018)
on GLORIA and on the Bi simulated training data.
'''

# %% imports
import os

import numpy as np
import pandas as pd
import xarray as xr
from pyowt.OpticalVariables import OpticalVariables
from pyowt.OWT import OWT
from sklearn.metrics import adjusted_rand_score

import config
import gloria
import spyrakos

os.makedirs(config.results_path, exist_ok=True)

# takes about an hour; the result is saved to gap_statistic_gloria.npz
run_gap_statistic = False


# %% functions

def classify_pyowt(rrs, wavelengths):
    '''Memberships u (n, 10), total membership and dominant type, as published.'''
    ov = OpticalVariables(Rrs=rrs[:, None, :], band=wavelengths.tolist())
    owt = OWT(ov.AVW, ov.Area, ov.NDI)
    return owt.u[:, 0, :], owt.utot[:, 0], owt.type_str[:, 0].astype(str), owt.classInfo.typeName


def cluster_spyrakos(rrs, wavelengths, k):
    coefficients, basis = spyrakos.spline_coefficients(rrs, wavelengths)
    kmeans = spyrakos.fit_kmeans(coefficients, k)
    labels = kmeans.labels_
    normalized = spyrakos.area_normalize(rrs, wavelengths)
    mean_spectra = np.array([normalized[labels == c].mean(axis=0) for c in range(k)])
    u = spyrakos.membership(coefficients, kmeans.cluster_centers_, basis)
    return dict(labels=labels, u=u, mean_spectra=mean_spectra)


# %% load data

table, gloria_wavelengths = gloria.load()
gloria_rrs, gloria_table, gloria_wavelengths = gloria.spectra(table, gloria_wavelengths)
print(f'GLORIA: {len(gloria_rrs)} spectra, {gloria_wavelengths[0]}-{gloria_wavelengths[-1]} nm')

bi = xr.open_dataset(config.bi_file)
bands = (bi['wavelen'] >= config.band_range[0]) & (bi['wavelen'] <= config.band_range[1])
bi_rrs = bi['Rrs'].values[:, bands]
bi_wavelengths = bi['wavelen'].values[bands]
bi_type = bi['type'].values.astype(str)
print(f'Bi: {len(bi_rrs)} spectra, {bi_wavelengths[0]}-{bi_wavelengths[-1]} nm')


# %% pyOWT

gloria_u, gloria_utot, gloria_owt, type_names = classify_pyowt(gloria_rrs, gloria_wavelengths)
bi_u, bi_utot, bi_owt, _ = classify_pyowt(bi_rrs, bi_wavelengths)

print(f'\npyOWT on Bi: dominant type = true type for {np.mean(bi_owt == bi_type):.3f}, '
      f'P(u_tot > 0.1) = {np.mean(bi_utot > 0.1):.3f}')
print(pd.crosstab(pd.Series(bi_type, name='true'), pd.Series(bi_owt, name='pyOWT')).to_string())
print(f'\npyOWT on GLORIA: P(u_tot > 0.1) = {np.mean(gloria_utot > 0.1):.3f}')
print(pd.Series(gloria_owt).value_counts().reindex(type_names + ['nan']).to_string())


# %% spyrakos

if run_gap_statistic:
    coefficients, _ = spyrakos.spline_coefficients(gloria_rrs, gloria_wavelengths)
    _, k_values, gaps, errors = spyrakos.gap_statistic(coefficients)
    np.savez(os.path.join(config.results_path, 'gap_statistic_gloria.npz'),
             k=k_values, gap=gaps, error=errors)

gloria_spyrakos = {k: cluster_spyrakos(gloria_rrs, gloria_wavelengths, k) for k in config.spyrakos_k}
bi_spyrakos = cluster_spyrakos(bi_rrs, bi_wavelengths, config.n_components)

for k, result in gloria_spyrakos.items():
    print(f'\nSpyrakos on GLORIA, k = {k}: cluster sizes {np.bincount(result["labels"]).tolist()}, '
          f'ARI with pyOWT {adjusted_rand_score(gloria_owt, result["labels"]):.3f}')
print(f'Bi (k = {config.n_components}): ARI with true type, Spyrakos '
      f'{adjusted_rand_score(bi_type, bi_spyrakos["labels"]):.3f}, '
      f'pyOWT {adjusted_rand_score(bi_type, bi_owt):.3f}')


# %% save

np.savez(os.path.join(config.results_path, 'baselines_gloria.npz'),
         gloria_id=gloria_table['GLORIA_ID'].to_numpy(str), wavelengths=gloria_wavelengths,
         pyowt_u=gloria_u, pyowt_utot=gloria_utot, pyowt_type=gloria_owt, type_names=type_names,
         **{f'spyrakos{k}_{key}': value for k, result in gloria_spyrakos.items()
            for key, value in result.items()})
np.savez(os.path.join(config.results_path, 'baselines_bi.npz'),
         bi_id=bi['ID'].values, wavelengths=bi_wavelengths, true_type=bi_type,
         pyowt_u=bi_u, pyowt_utot=bi_utot, pyowt_type=bi_owt, type_names=type_names,
         **{f'spyrakos_{key}': value for key, value in bi_spyrakos.items()})
print(f'saved to {config.results_path}')
