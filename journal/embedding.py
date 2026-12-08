'''
UMAP and t-SNE embeddings of the Bi simulated data and GLORIA, coloured by the baseline OWTs,
to see whether the spectra fall into separate clusters or form a continuum.
'''

# %% imports
import os

import matplotlib.pyplot as plt
import numpy as np
import pyowt
import umap
import xarray as xr
from sklearn.manifold import TSNE

import config
import gloria
import spyrakos

os.makedirs(config.figure_path, exist_ok=True)

n_per_type = 1000


# %% load data

bi_baselines = np.load(os.path.join(config.results_path, 'baselines_bi.npz'))
gloria_baselines = np.load(os.path.join(config.results_path, 'baselines_gloria.npz'))

rng = np.random.default_rng(config.random_seed)
bi_type = bi_baselines['true_type']
type_names = list(bi_baselines['type_names'])
subset = np.concatenate([rng.choice(np.flatnonzero(bi_type == t), n_per_type, replace=False)
                         for t in type_names])

bi = xr.open_dataset(config.bi_file)
bi_wavelengths = bi_baselines['wavelengths']
bi_rrs = bi['Rrs'].sel(wavelen=bi_wavelengths).values[subset]

gloria_wavelengths = gloria_baselines['wavelengths']
table, wavelengths = gloria.load()
gloria_rrs, gloria_table, _ = gloria.spectra(table, wavelengths)
assert (gloria_table['GLORIA_ID'].to_numpy() == gloria_baselines['gloria_id']).all()

centroids = xr.open_dataset(os.path.join(os.path.dirname(pyowt.__file__), 'data/v01/OWT_centroids.nc'))
type_colors = dict(zip(type_names, centroids.attrs['TypeColorHex'].split(', ')))


# %% embed

panels = [
    ('Bi, area-normalized', spyrakos.area_normalize(bi_rrs, bi_wavelengths),
     bi_type[subset], 'Bi type'),
    ('Bi, log10 Rrs', np.log10(np.clip(bi_rrs, 1e-6, None)), bi_type[subset], 'Bi type'),
    ('GLORIA, area-normalized', spyrakos.area_normalize(gloria_rrs, gloria_wavelengths),
     gloria_baselines['pyowt_type'], 'pyOWT type'),
    ('GLORIA, area-normalized', spyrakos.area_normalize(gloria_rrs, gloria_wavelengths),
     gloria_baselines['spyrakos13_labels'], 'Spyrakos k = 13'),
]

embeddings = {}
for title, features, _, _ in panels[:3]:
    print(f'embedding {title} ({len(features)} spectra)...')
    embeddings[title] = {
        'UMAP': umap.UMAP(random_state=config.random_seed).fit_transform(features),
        't-SNE': TSNE(random_state=config.random_seed).fit_transform(features),
    }


# %% plot

fig, axes = plt.subplots(2, len(panels), figsize=(4 * len(panels), 8))
for col, (title, _, labels, legend_title) in enumerate(panels):
    for row, method in enumerate(['UMAP', 't-SNE']):
        ax = axes[row, col]
        xy = embeddings[title][method]
        for i, label in enumerate(np.unique(labels)):
            color = type_colors.get(label, plt.cm.tab20(i % 20))
            ax.scatter(*xy[labels == label].T, s=2, color=color, label=label, rasterized=True)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f'{method}: {title}\ncoloured by {legend_title}', fontsize=9)
    axes[1, col].legend(markerscale=4, fontsize=6, ncol=2, loc='upper center',
                        bbox_to_anchor=(0.5, -0.02), frameon=False)

fig.tight_layout()
fig.savefig(os.path.join(config.figure_path, 'embedding_umap_tsne.png'), dpi=200)
plt.show()
