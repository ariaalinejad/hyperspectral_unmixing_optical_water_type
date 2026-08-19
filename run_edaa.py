# %% imports
import matplotlib.pyplot as plt
import numpy as np
import os
import sys
import xarray as xr

from edaa import BlindEDAA
from spectra_selection import filter_valid_spectra, normalize, select_spectra

# %% definitions and configurations

n_scenes = 1 # number of scenes to process (for testing, max is 12)

n_components = 4 # number of components we want to output

num_pixels_per_scene = 2000

# how the training spectra are picked. AA endmembers are extreme points, so a
# uniform random subsample misses them; see spectra_selection.py.
# 'random' | 'farthest' | 'hull' | 'hybrid'
selection_method = 'hybrid'
selection_seed = 42

# reject spectra brighter than this at 1618/2131 nm -- water is black in the
# SWIR, so this catches the thin cloud/haze that the l2_flags CLDICE mask misses
# (4-32% of pixels depending on the scene). None disables.
swir_thresh = 0.01

np.random.seed(42) # set random seed for reproducibility

data_path = '/home/ariaa/smallSatLab/data/PACE/belguim_owt_dataset' # path to pace data to run edaa on

# %% functions

def compute_full_abundance_map(filepath, model, endmembers, dimensions):
    '''
    Apply already-fit endmembers to every valid (non-NaN / water) pixel in a
    scene, and scatter the resulting abundances back into their original
    spatial location, producing a full-resolution abundance map (everything
    else -- land / masked pixels -- is left as NaN).
    '''
    pace_xr = xr.open_dataset(filepath)
    pace_spectra_flat = pace_xr['rhos'].values.reshape(-1, pace_xr['rhos'].shape[-1])

    # same filter as training, so cloud pixels stay NaN in the map rather than
    # being unmixed against water endmembers
    keep = filter_valid_spectra(pace_spectra_flat,
                                wavelengths=pace_xr['wavelength_3d'].values,
                                swir_thresh=swir_thresh)
    valid_indices = np.where(keep)[0]

    valid_spectra_norm = normalize(pace_spectra_flat[valid_indices])

    abundances = model.transform(valid_spectra_norm.T, endmembers)  # (p, n_valid)

    n_lines, n_pixels_per_line = int(dimensions[0]), int(dimensions[1])
    p = abundances.shape[0]
    flat_map = np.full((n_lines * n_pixels_per_line, p), np.nan)
    flat_map[valid_indices, :] = abundances.T
    return flat_map.reshape(n_lines, n_pixels_per_line, p)


def plot_analysis(label, spatial_maps, components, wavelengths):

    # plot loadings
    fig, ax = plt.subplots(n_components // 2, 2, figsize=(10, 6))
    for i in range(n_components):
        ax.flatten()[i].plot(wavelengths[:100], components[i, :100])
        ax.flatten()[i].set_title(f"{label} Component {i}")
        ax.flatten()[i].set_xlabel('Wavelength (nm)')
        ax.flatten()[i].set_ylabel('Component')
        ax.flatten()[i].grid()
    plt.tight_layout()
    plt.show()

    # plot the reconstructed spatial abundance map for each scene
    for scene_idx, spatial_map in enumerate(spatial_maps):
        fig, ax = plt.subplots(n_components // 4, 4, figsize=(12, 8), sharex=True, sharey=True)
        for i in range(n_components):
            im = ax.flatten()[i].imshow(spatial_map[:, :, i])
            ax.flatten()[i].set_title(f"{label} abundance {i}")
            fig.colorbar(im, ax=ax.flatten()[i])
        plt.suptitle(f"{label} Components - Scene {scene_idx}")
        plt.tight_layout()
        plt.show()

# %% load data

all_pace_spectra_flat = np.empty((0,122))
processed_filepaths = []  # scenes used for training, reused later to unmix every water pixel
i = 0
for filename in sorted(f for f in os.listdir(data_path) if f.endswith('_water.nc')):
    i += 1
    filepath = os.path.join(data_path, filename)
    print(f"Processing {filepath}...")

    pace_xr = xr.open_dataset(filepath)

    # drop unusable spectra, then pick a spectrally diverse training subset
    # rather than a uniform random one
    pace_spectra_flat = pace_xr['rhos'].values.reshape(-1, pace_xr['rhos'].shape[-1])
    keep = filter_valid_spectra(pace_spectra_flat,
                                wavelengths=pace_xr['wavelength_3d'].values,
                                swir_thresh=swir_thresh)
    pace_nan_removed = pace_spectra_flat[keep]

    selected = select_spectra(normalize(pace_nan_removed), num_pixels_per_scene,
                              method=selection_method, seed=selection_seed)
    print(f"  {keep.sum()} usable spectra -> selected {len(selected)} via '{selection_method}'")

    # append the selected spectra to the list
    all_pace_spectra_flat = np.concatenate((all_pace_spectra_flat, pace_nan_removed[selected,:]), axis=0)
    processed_filepaths.append(filepath)
    # save the wavelengths and dimensions for plotting later
    if 'wavelengths' not in locals() or 'dimensions' not in locals():
        wavelengths = pace_xr['wavelength_3d'].values
        dimensions = pace_xr['rhos'].shape[:2]
    if i >= n_scenes:
        break

data_cube = np.array(all_pace_spectra_flat)

# Normalize per sample (L2 norm)
data_cube_norm = normalize(data_cube)


# %% run model

model = BlindEDAA(M=10, T=30, K1=10, K2=10, AA_init=True)
endmembers, abundances_edaa = model.solve(Y=data_cube_norm.T, p=n_components)

# apply the fitted endmembers to every water pixel in each processed scene
full_spatial_maps = [
    compute_full_abundance_map(filepath, model, endmembers, dimensions)
    for filepath in processed_filepaths
]
plot_analysis('EDAA', full_spatial_maps, endmembers.T, wavelengths)