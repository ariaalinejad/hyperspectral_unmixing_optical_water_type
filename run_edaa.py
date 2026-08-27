# %% imports
import matplotlib.pyplot as plt
import numpy as np
import os
import xarray as xr

from edaa import BlindEDAA
from spectra_selection import (band_mask, filter_valid_spectra, normalize,
                               select_spectra)

# %% definitions and configurations

target = 'baltic_sea' # 'belgium', 'mediterranean' or 'baltic_sea'

n_scenes = 13 # number of scenes to process (for testing, max is 13)

# 5 minimises held-out reconstruction error on AOP Rrs (0.0493, vs 0.0517 at p=3
# and 0.0567 at p=8) while keeping every archetype at least 20 deg apart in SAM.
n_components = 5 # number of components we want to output

num_pixels_per_scene = 5000

# scenes with fewer usable water spectra than this are skipped. Baltic winter
# scenes return literally zero -- at 55-66 deg N the December sun never clears
# the HISOLZEN threshold.
min_usable_spectra = 1000

# AA endmembers are extreme points, so a uniform random subsample misses them;
# select_spectra picks a spectrally diverse subset instead (spectra_selection.py).
selection_seed = 42

# variable holding the spectra. 'Rrs' for the AOP product, 'rhos' for SFREFL.
spectra_var = 'Rrs'

# Bands the model is fitted on. Outside 400-700nm the retrievals are mostly
# noise -- 40% of AOP spectra go negative at 346nm and 45% at 719nm -- and the
# water-constituent signal lives inside it.
band_range = (400.0, 700.0)

# reject spectra brighter than this at 1618/2131 nm -- water is black in the
# SWIR, so this catches thin cloud/haze that the l2_flags CLDICE mask misses.
# Must be None for AOP Rrs, which stops at 719nm and has no SWIR bands.
swir_thresh = None

np.random.seed(42) # set random seed for reproducibility

# must match the `product` set in download_pace.py -- each product lives in its
# own subdirectory so Rrs and rhos scenes never mix
product = 'AOP'

datasets = {
    'belgium':       'belguim_owt_dataset',
    'mediterranean': 'mediterranean_owt_dataset',
    'baltic_sea':    'baltic_sea_owt_dataset',
}
# path to pace data to run edaa on
data_path = os.path.join('/home/ariaa/smallSatLab/data/PACE', datasets[target], product)

# %% functions

def compute_full_abundance_map(filepath, model, endmembers):
    '''
    Apply already-fit endmembers to every valid (non-NaN / water) pixel in a
    scene, and scatter the resulting abundances back into their original
    spatial location, producing a full-resolution abundance map (everything
    else -- land / masked pixels -- is left as NaN).
    '''
    pace_xr = xr.open_dataset(filepath)
    wavelengths = pace_xr['wavelength_3d'].values
    pace_spectra_flat = pace_xr[spectra_var].values.reshape(-1, len(wavelengths))

    # same filter as training, so cloud pixels stay NaN in the map rather than
    # being unmixed against water endmembers
    keep = filter_valid_spectra(pace_spectra_flat, wavelengths=wavelengths,
                                swir_thresh=swir_thresh, band_range=band_range)
    valid_indices = np.where(keep)[0]

    bands = band_mask(wavelengths, band_range)
    valid_spectra_norm = normalize(pace_spectra_flat[np.ix_(valid_indices, bands)])

    abundances = model.transform(valid_spectra_norm.T, endmembers)  # (p, n_valid)

    # granules do not all share a line count, so take the shape from this scene
    # rather than from whichever one happened to be loaded first
    n_lines, n_pixels_per_line = pace_xr[spectra_var].shape[:2]
    p = abundances.shape[0]
    flat_map = np.full((n_lines * n_pixels_per_line, p), np.nan)
    flat_map[valid_indices, :] = abundances.T
    return flat_map.reshape(n_lines, n_pixels_per_line, p)


def scene_rgb(filepath, pct=(2, 98), gamma=0.7):
    '''
    Build a display RGB image from the three bands that download_pace.py keeps
    even for masked-out pixels.

    Those pixels are NaN in every other band, so they never enter the fit, but
    they still carry colour here -- which lets the abundance maps be drawn over a
    true-colour backdrop rather than over blank holes.

    Returns an (n_lines, n_pixels, 3) float array in [0, 1], or None if the
    scene predates the rgb_wavelengths attribute.
    '''
    ds = xr.open_dataset(filepath)
    targets = ds.attrs.get('rgb_wavelengths')
    if targets is None:
        return None

    wavelengths = ds['wavelength_3d'].values
    idx = [int(np.argmin(np.abs(wavelengths - t))) for t in np.atleast_1d(targets)]
    rgb = ds[spectra_var].values[:, :, idx].astype(np.float32)

    # One stretch shared by all three channels, not one per channel. Rrs in the
    # red is roughly an order of magnitude smaller than in the blue, so
    # equalising each channel separately would amplify the red channel to full
    # scale and render blue water as pink. A joint stretch keeps the true
    # relative colour; the percentiles only set overall brightness.
    finite = np.isfinite(rgb)
    if finite.any():
        lo, hi = np.percentile(rgb[finite], pct)
        if hi > lo:
            rgb = np.clip((rgb - lo) / (hi - lo), 0, 1) ** gamma

    # neutral grey wherever even the RGB bands have no retrieval, so the plot
    # reads as "no data" rather than as black water
    return np.where(np.isfinite(rgb), rgb, 0.15)


def plot_analysis(label, spatial_maps, components, wavelengths, filepaths=None):

    # ceil division, so an odd number of components still gets enough axes
    n_rows = -(-n_components // 2)

    # plot loadings
    fig, ax = plt.subplots(n_rows, 2, figsize=(10, 3 * n_rows), squeeze=False)
    for i in range(n_components):
        ax.flatten()[i].plot(wavelengths, components[i])
        ax.flatten()[i].set_title(f"{label} Component {i}")
        ax.flatten()[i].set_xlabel('Wavelength (nm)')
        ax.flatten()[i].set_ylabel('Component')
        ax.flatten()[i].grid()
    for i in range(n_components, n_rows * 2):
        ax.flatten()[i].axis('off')
    plt.tight_layout()
    plt.show()

    # abundances render over the true-colour scene, so land and cloud stay
    # visible as context instead of being blank
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad(alpha=0)

    # plot the reconstructed spatial abundance map for each scene
    for scene_idx, spatial_map in enumerate(spatial_maps):
        backdrop = None if filepaths is None else scene_rgb(filepaths[scene_idx])

        fig, ax = plt.subplots(n_rows, 2, figsize=(9, 4 * n_rows), sharex=True, sharey=True, squeeze=False)
        for i in range(n_components):
            axis = ax.flatten()[i]
            if backdrop is not None:
                axis.imshow(backdrop)
            im = axis.imshow(np.ma.masked_invalid(spatial_map[:, :, i]),
                             cmap=cmap, vmin=0, vmax=1)
            axis.set_title(f"{label} abundance {i}")
            fig.colorbar(im, ax=axis)
        for i in range(n_components, n_rows * 2):
            ax.flatten()[i].axis('off')
        plt.suptitle(f"{label} Components - Scene {scene_idx}")
        plt.tight_layout()
        plt.show()

# %% load data

all_pace_spectra_flat = None
processed_filepaths = []  # scenes used for training, reused later to unmix every water pixel
i = 0
for filename in sorted(f for f in os.listdir(data_path) if f.endswith('_water.nc')):
    filepath = os.path.join(data_path, filename)
    print(f"Processing {filepath}...")

    pace_xr = xr.open_dataset(filepath)

    # drop unusable spectra, then pick a spectrally diverse training subset
    # rather than a uniform random one
    scene_wavelengths = pace_xr['wavelength_3d'].values
    pace_spectra_flat = pace_xr[spectra_var].values.reshape(-1, len(scene_wavelengths))
    keep = filter_valid_spectra(pace_spectra_flat, wavelengths=scene_wavelengths,
                                swir_thresh=swir_thresh, band_range=band_range)

    # High-latitude winter scenes can come back completely empty -- above ~55 deg
    # the December sun never clears the HISOLZEN threshold, so every pixel is
    # rejected. Skip those rather than feeding an empty array to the selector.
    if keep.sum() < min_usable_spectra:
        print(f"  skipped: only {keep.sum()} usable spectra "
              f"(need {min_usable_spectra})")
        continue

    pace_nan_removed = pace_spectra_flat[keep][:, band_mask(scene_wavelengths, band_range)]

    selected = select_spectra(normalize(pace_nan_removed), num_pixels_per_scene,
                              seed=selection_seed)
    print(f"  {keep.sum()} usable spectra -> selected {len(selected)}")
    i += 1

    # append the selected spectra to the list
    chosen = pace_nan_removed[selected, :]
    all_pace_spectra_flat = (chosen if all_pace_spectra_flat is None
                             else np.concatenate((all_pace_spectra_flat, chosen), axis=0))
    processed_filepaths.append(filepath)
    # save the fitted wavelength grid for plotting later
    if 'wavelengths' not in locals():
        wavelengths = scene_wavelengths[band_mask(scene_wavelengths, band_range)]
    if i >= n_scenes:
        break

data_cube = np.array(all_pace_spectra_flat)

# Normalize per sample (L2 norm)
data_cube_norm = normalize(data_cube)


# %% run model

model = BlindEDAA(M=10, T=30, K1=10, K2=10, AA_init=True) # M = 200, T=50, K_1=K_2=30
endmembers, abundances_edaa = model.solve(Y=data_cube_norm.T, p=n_components)

print("computing full spatial abundance maps for each scene...")
# apply the fitted endmembers to every water pixel in each processed scene
full_spatial_maps = [
    compute_full_abundance_map(filepath, model, endmembers)
    for filepath in processed_filepaths
]
plot_analysis('EDAA', full_spatial_maps, endmembers.T, wavelengths,
              filepaths=processed_filepaths)