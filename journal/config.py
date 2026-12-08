'''
Shared configuration for the journal project.
'''

import os

# %% data

data_path = '/home/ariaa/smallSatLab/data'

bi_path = os.path.join(data_path, 'bi_owt')
bi_file = os.path.join(bi_path, 'owt_BH2024_training_data_hyper.nc')
bi_url = 'https://zenodo.org/api/records/12803329/files/owt_BH2024_training_data_hyper.nc/content'
bi_md5 = '893c5287a686f18d909525628734f025'

gloria_path = os.path.join(data_path, 'GLORIA')

results_path = os.path.join(data_path, 'owt_journal')
figure_path = '/home/ariaa/smallSatLab/output_figures/unmixing_for_owt/journal'


# %% spectra

band_range = (400.0, 800.0)


# %% model

n_components = 10

# common 2 nm grid of the Bi data; GLORIA (1 nm) is subsampled onto it
wavelength_step = 2

# training spectra drawn from the 100,000 Bi spectra by spectra_selection.select_spectra
n_train_bi = 10000

edaa_kwargs = dict(M=200, T=50, K1=30, K2=30, AA_init=True)


# %% spyrakos et al. 2018

# 25 cubic B-splines: knots ~30 nm apart over 400-500, ~15 nm over 500-750, one interval 750-800
spline_knots = [430, 460, 490] + list(range(500, 741, 15)) + [750]
kmeans_starts = 50
# the gap statistic rose monotonically over k = 2-20 on GLORIA (no natural k), so k is fixed:
# 13 as published, and 10 to match Bi and the archetypes
spyrakos_k = [13, 10]
gap_k_range = range(2, 21)
gap_references = 500
random_seed = 42
