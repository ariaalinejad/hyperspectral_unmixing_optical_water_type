'''
Phase 3: fit EDAA archetypes on the Bi simulated data, on GLORIA, and on both, then unmix every
spectrum of both datasets with each fit.
'''

# %% imports
import os
import sys

import numpy as np
import xarray as xr

import config
import gloria
from common.edaa import BlindEDAA
from common.spectra_selection import normalize, select_spectra

fits = sys.argv[1:] or ['bi', 'gloria', 'both']


# %% load data on a common grid

grid = np.arange(config.band_range[0], config.band_range[1] + 1, config.wavelength_step).astype(int)

bi = xr.open_dataset(config.bi_file)
bi_rrs = bi['Rrs'].sel(wavelen=grid).values

table, wavelengths = gloria.load()
gloria_rrs, gloria_table, wavelengths = gloria.spectra(table, wavelengths)
gloria_rrs = gloria_rrs[:, np.searchsorted(wavelengths, grid)]

bi_norm, gloria_norm = normalize(bi_rrs), normalize(gloria_rrs)
bi_train = select_spectra(bi_norm, config.n_train_bi, seed=config.random_seed)
training_sets = {
    'bi': bi_norm[bi_train],
    'gloria': gloria_norm,
    'both': np.concatenate([bi_norm[bi_train], gloria_norm]),
}
print(f'{len(grid)} bands; training spectra: '
      + ', '.join(f'{name} {len(training_sets[name])}' for name in fits))


# %% fit and unmix

def unmix(model, spectra, endmembers):
    '''Abundances (n, p) and relative residual norms, as in poster/run_edaa.unmix_scene.'''
    abundances = model.transform(spectra.T, endmembers)
    difference = spectra.T - endmembers @ abundances
    return abundances.T, np.linalg.norm(difference, axis=0), difference.T


for name in fits:
    model = BlindEDAA(**config.edaa_kwargs)
    endmembers, _ = model.solve(Y=training_sets[name].T, p=config.n_components,
                                seed=config.random_seed)

    bi_abundances, bi_residual, bi_difference = unmix(model, bi_norm, endmembers)
    gloria_abundances, gloria_residual, gloria_difference = unmix(model, gloria_norm, endmembers)
    print(f'{name}: median residual Bi {np.median(bi_residual):.4f}, '
          f'GLORIA {np.median(gloria_residual):.4f}')

    np.savez(os.path.join(config.results_path, f'edaa_{name}.npz'),
             endmembers=endmembers, wavelengths=grid, bi_train=bi_train,
             archetype_weights=model.Xmap, edaa_kwargs=str(config.edaa_kwargs),
             bi_abundances=bi_abundances, bi_residual=bi_residual,
             bi_spectral_residual=bi_difference.astype(np.float32),
             gloria_id=gloria_table['GLORIA_ID'].to_numpy(str),
             gloria_abundances=gloria_abundances, gloria_residual=gloria_residual,
             gloria_spectral_residual=gloria_difference.astype(np.float32))
