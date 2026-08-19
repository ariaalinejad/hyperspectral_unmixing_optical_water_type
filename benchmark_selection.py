'''
Benchmark spectra-selection strategies for AA/EDAA endmember estimation.

Question being answered: how few spectra can we fit endmembers on, and by what
selection rule, while still explaining the whole scene?

Two metrics, because either alone is misleading:

  accuracy  -- relative reconstruction error of a fixed held-out set of water
               pixels, unmixed with the endmembers fit on the subset. Directly
               measures "do these endmembers explain the scene", needs no
               ground truth.
  stability -- spread of matched endmember spectral angle across repeated runs
               with different random pools. Catches a selector that only looked
               good by luck; an unstable selector is useless even if one run
               happened to score well.
'''

# %% imports
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from edaa import BlindEDAA
from spectra_selection import (filter_valid_spectra, match_endmembers,
                               normalize, relative_reconstruction_error,
                               select_spectra)

# %% configuration

data_path = '/home/ariaa/smallSatLab/data/PACE/belguim_owt_dataset'
scene = 'PACE_OCI.20250401T122716.L2.SFREFL.V3_1_water.nc'  # least cloudy scene

n_components = 4
swir_thresh = 0.01

methods = ['random', 'farthest', 'hull', 'hybrid']
k_values = [200, 500, 1000, 2000, 5000]
seeds = [0, 1, 2, 3]

pool_size = 200_000   # candidate pool each seed draws, mimics a realistic budget
eval_size = 100_000   # fixed held-out pixels the error is measured on

out_dir = os.path.dirname(os.path.abspath(__file__))

# %% load

print(f'loading {scene} ...')
ds = xr.open_dataset(os.path.join(data_path, scene))
wavelengths = ds['wavelength_3d'].values
X = ds['rhos'].values.reshape(-1, ds['rhos'].shape[-1])

keep = filter_valid_spectra(X, wavelengths=wavelengths, swir_thresh=swir_thresh)
Xn = normalize(X[keep])
print(f'{keep.sum()} usable water spectra of {len(X)} pixels')

# fixed evaluation set, identical for every method/k/seed so the comparison is fair
rng = np.random.default_rng(12345)
eval_idx = rng.choice(len(Xn), size=min(eval_size, len(Xn)), replace=False)
Y_eval = Xn[eval_idx].T          # (L, n_eval)
print(f'evaluating on a fixed held-out set of {Y_eval.shape[1]} pixels')

# %% run grid

model = BlindEDAA(M=10, T=30, K1=10, K2=10, AA_init=True)

records = []   # (method, k, seed, err, t_select, t_solve)
endmembers = {}  # (method, k, seed) -> E

for method in methods:
    for k in k_values:
        for seed in seeds:
            pool = np.random.default_rng(1000 + seed).choice(
                len(Xn), size=min(pool_size, len(Xn)), replace=False)
            Xpool = Xn[pool]

            t0 = time.time()
            sel = select_spectra(Xpool, k, method=method, seed=seed)
            t_select = time.time() - t0

            t0 = time.time()
            E, _ = model.solve(Y=Xpool[sel].T, p=n_components)
            t_solve = time.time() - t0

            A = model.transform(Y_eval, E)
            err = relative_reconstruction_error(Y_eval, E, A)

            records.append((method, k, seed, err, t_select, t_solve))
            endmembers[(method, k, seed)] = E
            print(f'{method:<9} k={k:<5} seed={seed}  err={err:.5f}  '
                  f'select={t_select:5.2f}s solve={t_solve:5.2f}s', flush=True)

# %% aggregate

def summarize(method, k):
    '''mean/std reconstruction error, and mean pairwise matched SAM across seeds'''
    errs = [r[3] for r in records if r[0] == method and r[1] == k]
    Es = [endmembers[(method, k, s)] for s in seeds]
    sams = []
    for a in range(len(Es)):
        for b in range(a + 1, len(Es)):
            _, sam = match_endmembers(Es[a], Es[b])
            sams.append(sam.mean())
    return np.mean(errs), np.std(errs), np.mean(sams)

print('\n' + '=' * 74)
print(f"{'method':<10}{'k':>6}{'recon err':>12}{'+/- std':>10}{'stability SAM':>16}")
print('-' * 74)
summary = {}
for method in methods:
    for k in k_values:
        mu, sd, sam = summarize(method, k)
        summary[(method, k)] = (mu, sd, sam)
        print(f'{method:<10}{k:>6}{mu:>12.5f}{sd:>10.5f}{sam:>13.2f} deg')
    print('-' * 74)

np.savez(os.path.join(out_dir, 'selection_benchmark.npz'),
         records=np.array(records, dtype=object), allow_pickle=True)

# %% plot

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for method in methods:
    mu = [summary[(method, k)][0] for k in k_values]
    sd = [summary[(method, k)][1] for k in k_values]
    sam = [summary[(method, k)][2] for k in k_values]
    axes[0].errorbar(k_values, mu, yerr=sd, marker='o', capsize=3, label=method)
    axes[1].plot(k_values, sam, marker='o', label=method)

axes[0].set_xscale('log'); axes[0].set_xlabel('training spectra (k)')
axes[0].set_ylabel('relative reconstruction error')
axes[0].set_title('Accuracy on held-out water pixels (lower = better)')
axes[0].grid(alpha=.3); axes[0].legend()

axes[1].set_xscale('log'); axes[1].set_xlabel('training spectra (k)')
axes[1].set_ylabel('mean matched endmember SAM across seeds (deg)')
axes[1].set_title('Instability across random pools (lower = better)')
axes[1].grid(alpha=.3); axes[1].legend()

plt.tight_layout()
plt.savefig(os.path.join(out_dir, 'selection_benchmark.png'), dpi=110)
plt.show()
print(f"\nwrote {os.path.join(out_dir, 'selection_benchmark.png')}")
