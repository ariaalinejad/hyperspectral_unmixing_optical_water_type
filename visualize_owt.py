'''
Visual diagnostics for the fitted optical water types.

Three questions, three groups of figures:

1. What is each archetype made of?  Correlation heatmap, per-archetype
   distributions of the retrieved constituents, and abundance-vs-constituent
   density plots. Because reflectance mixes nonlinearly, the archetypes are
   water *types* rather than constituent spectra -- these figures are how the
   constituent meaning is recovered, by asking what each type covaries with.

2. Where does the model fail?  Per-pixel reconstruction residual, mapped
   spatially, summarised per scene, and broken down by wavelength. A spatially
   structured residual means a water type is missing from the set; a
   wavelength-structured one means the archetypes cannot reproduce a spectral
   feature.

3. How does composition vary between scenes?  A radar plot of each scene's mean
   abundance per archetype, scaled against the largest value any scene reaches
   on that axis, plus a simplex plot showing where the individual pixels sit
   inside the archetype polygon.

Run directly to write every figure to `figure_dir`.
'''

# %% imports
import os

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.patches import Polygon
from scipy.stats import spearmanr

import interpret_endmembers as ie
from spectra_selection import normalize

# %% configuration

aop_path = ie.aop_path
iop_path = ie.iop_path
bgc_path = os.path.join(ie.base_path, f'{ie.target}_owt_dataset', 'BGC')

figure_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')

# constituents pulled from the matched IOP/BGC granules, as
# label -> (product_dir, variable, is_hyperspectral)
constituents = {
    'chl-a':  (bgc_path, 'chlor_a',  False),   # mg m-3, the BGC retrieval
    'aph':    (iop_path, 'aph',      True),    # phytoplankton absorption, m-1
    'CDOM':   (iop_path, 'adg_442',  False),   # CDOM + detritus absorption, m-1
    'TSS':    (iop_path, 'bbp_442',  False),   # particle backscatter, m-1
    'POC':    (bgc_path, 'poc',      False),   # particulate organic carbon
}

# pixels drawn per scene for the scatter/simplex figures -- plotting millions of
# points produces an unreadable blob and a very large file
n_plot_samples = 4000

# %% helpers


def scene_label(filename):
    '''`PACE_OCI.20250402T112420...` -> `2025-04-02`, for legends and axes.'''
    stamp = filename.split('.')[1]
    return f'{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}'


def matched_file(directory, filename):
    '''The granule in `directory` sharing this AOP granule's timestamp.'''
    if not os.path.isdir(directory):
        return None
    stem = filename.split('.L2.')[0]
    hits = [f for f in os.listdir(directory)
            if f.startswith(stem) and f.endswith('_water.nc')]
    return os.path.join(directory, hits[0]) if hits else None


def load_constituents(filename, wavelength=442.0):
    '''
    Flat (n_pixels,) arrays of every constituent available for this scene.

    Hyperspectral variables are sampled at the band nearest `wavelength`;
    anything whose granule or variable is missing is simply absent from the
    result, so the figures shrink rather than fail.
    '''
    out = {}
    for label, (directory, variable, hyperspectral) in constituents.items():
        path = matched_file(directory, filename)
        if path is None:
            continue
        ds = xr.open_dataset(path)
        if variable not in ds.data_vars:
            continue
        if hyperspectral:
            bands = ds['wavelength_3d'].values
            band = int(np.argmin(np.abs(bands - wavelength)))
            out[label] = ds[variable].values[:, :, band].ravel()
        else:
            out[label] = ds[variable].values.ravel()
    return out


def scene_abundances(filepath, model, endmembers):
    '''
    Unmix one scene.

    Returns (abundances (p, n_valid), residuals (n_valid,), valid_indices,
    spectral_residual (L,), scene_shape).

    The residual is `||y - E a||` on L2-normalised spectra, so it is already a
    relative error: `||y|| == 1`. `spectral_residual` is the mean *signed*
    residual per band, which shows systematic misfit rather than its magnitude.
    '''
    usable, keep, _, shape = ie.scene_spectra(filepath)
    Y = normalize(usable).T                       # (L, n_valid)
    A = model.transform(Y, endmembers)            # (p, n_valid)
    reconstruction = endmembers @ A
    difference = Y - reconstruction
    return (A, np.linalg.norm(difference, axis=0), np.where(keep)[0],
            difference.mean(axis=1), shape)


def _save(fig, name):
    os.makedirs(figure_dir, exist_ok=True)
    path = os.path.join(figure_dir, name)
    fig.savefig(path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f'  wrote {path}')
    return path


# %% 1. archetype <-> constituent relationships

def plot_constituent_relationships(results, labels=None):
    '''
    Three views of what each archetype is made of.

    (a) heatmap of Spearman rho, archetype x constituent -- the summary;
    (b) violin of each constituent grouped by the archetype that dominates the
        pixel, which answers "if a pixel is classified as OWT k, what is its
        chlorophyll?" in the units a user actually cares about;
    (c) abundance against constituent as a 2D density, which shows whether a
        correlation is a real trend or an artefact of a few extreme pixels.

    Rank correlation throughout: abundance-to-concentration is monotonic but far
    from linear, and Pearson on log-normal constituents is misleading.
    '''
    pooled_abundance = np.concatenate([r['abundances'] for r in results], axis=1)
    pooled = {}
    for label in constituents:
        columns = [r['constituents'][label][r['valid_indices']]
                   for r in results if label in r['constituents']]
        if columns:
            pooled[label] = np.concatenate(columns)
    if not pooled:
        print('  no constituent granules matched; skipping')
        return

    present = list(pooled)
    p = pooled_abundance.shape[0]
    names = labels or [f'AA_{k + 1}' for k in range(p)]

    # ---- (a) correlation heatmap ----
    rho = np.full((p, len(present)), np.nan)
    for j, label in enumerate(present):
        values = pooled[label]
        good = np.isfinite(values)
        for k in range(p):
            rho[k, j] = spearmanr(pooled_abundance[k, good], values[good]).statistic

    fig, ax = plt.subplots(figsize=(1.5 * len(present) + 3, 0.7 * p + 2.5))
    im = ax.imshow(rho, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    ax.set_xticks(range(len(present)), present)
    ax.set_yticks(range(p), names)
    for k in range(p):
        for j in range(len(present)):
            ax.text(j, k, f'{rho[k, j]:+.2f}', ha='center', va='center',
                    color='white' if abs(rho[k, j]) > 0.5 else 'black', fontsize=9)
    ax.set_title('Spearman rho: archetype abundance vs retrieved constituent\n'
                 f'(pooled over {len(results)} scenes, {pooled_abundance.shape[1]:,} pixels)')
    fig.colorbar(im, ax=ax, label='rho')
    _save(fig, '1a_constituent_correlation_heatmap.png')

    # ---- (b) constituent distribution per dominant archetype ----
    dominant = pooled_abundance.argmax(axis=0)
    fig, axes = plt.subplots(1, len(present), figsize=(3.2 * len(present), 4.2),
                             squeeze=False)
    for j, label in enumerate(present):
        axis = axes[0, j]
        values = pooled[label]
        groups, positions = [], []
        for k in range(p):
            sel = (dominant == k) & np.isfinite(values) & (values > 0)
            if sel.sum() > 50:
                groups.append(np.log10(values[sel]))
                positions.append(k + 1)
        if groups:
            parts = axis.violinplot(groups, positions=positions, showmedians=True)
            for body in parts['bodies']:
                body.set_alpha(0.7)
        axis.set_xticks(range(1, p + 1), names, rotation=45, ha='right')
        axis.set_title(label)
        axis.set_ylabel(f'log10({label})' if j == 0 else '')
        axis.grid(alpha=0.3, axis='y')
    fig.suptitle('Constituent distribution by dominant archetype '
                 '(each pixel assigned to its largest abundance)')
    _save(fig, '1b_constituent_by_dominant_archetype.png')

    # ---- (c) abundance vs constituent density, strongest pair per archetype ----
    fig, axes = plt.subplots(1, p, figsize=(3.2 * p, 3.6), squeeze=False)
    for k in range(p):
        axis = axes[0, k]
        j = int(np.nanargmax(np.abs(rho[k])))
        label = present[j]
        values = pooled[label]
        good = np.isfinite(values) & (values > 0)
        axis.hexbin(pooled_abundance[k, good], np.log10(values[good]),
                    gridsize=45, bins='log', cmap='viridis', mincnt=1)
        axis.set_xlabel(f'{names[k]} abundance')
        axis.set_ylabel(f'log10({label})' if k == 0 else '')
        axis.set_title(f'{names[k]} vs {label}\nrho = {rho[k, j]:+.2f}', fontsize=10)
        axis.grid(alpha=0.3)
    fig.suptitle('Each archetype against the constituent it tracks most strongly')
    _save(fig, '1c_abundance_vs_constituent_density.png')

    return rho, present


# %% 2. residuals

def plot_residuals(results, wavelengths, labels=None):
    '''
    Where and how the archetype set fails to reproduce the observed spectra.

    Three views again: a spatial map per scene (structure here means a missing
    water type), a per-scene distribution, and the mean signed residual against
    wavelength (structure here means a spectral feature the set cannot form).
    '''
    n = len(results)

    # ---- (a) residual maps ----
    columns = min(4, n)
    rows = -(-n // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(4 * columns, 4.2 * rows),
                             squeeze=False)
    # a shared scale, otherwise each scene is normalised to its own worst pixel
    # and they cannot be compared
    high = np.percentile(np.concatenate([r['residuals'] for r in results]), 99)
    for i, result in enumerate(results):
        axis = axes[i // columns, i % columns]
        flat = np.full(result['shape'][0] * result['shape'][1], np.nan)
        flat[result['valid_indices']] = result['residuals']
        im = axis.imshow(np.ma.masked_invalid(flat.reshape(result['shape'])),
                         cmap='magma', vmin=0, vmax=high)
        axis.set_title(f"{result['label']}\nmedian {np.median(result['residuals']):.4f}",
                       fontsize=10)
        axis.set_xticks([]); axis.set_yticks([])
        # grey, so "no retrieval" is not confusable with "zero residual"
        axis.set_facecolor('0.9')
        fig.colorbar(im, ax=axis, fraction=0.046)
    for i in range(n, rows * columns):
        axes[i // columns, i % columns].axis('off')
    fig.suptitle('Per-pixel relative reconstruction residual  ||y - E a||  '
                 '(shared colour scale)')
    _save(fig, '2a_residual_maps.png')

    # ---- (b) per-scene distribution ----
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    order = np.argsort([np.median(r['residuals']) for r in results])
    axes[0].boxplot([results[i]['residuals'] for i in order], showfliers=False)
    axes[0].set_xticks(range(1, len(order) + 1),
                       [results[i]['label'] for i in order])
    axes[0].set_ylabel('relative residual')
    axes[0].set_title('Residual by scene (boxes: quartiles, whiskers 1.5 IQR)')
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].grid(alpha=0.3, axis='y')

    for result in results:
        values = np.sort(result['residuals'])
        axes[1].plot(values, np.linspace(0, 1, len(values)),
                     label=result['label'], lw=1.2)
    axes[1].set_xlabel('relative residual')
    axes[1].set_ylabel('cumulative fraction of pixels')
    axes[1].set_title('Residual CDF')
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=7, ncol=2)
    _save(fig, '2b_residual_by_scene.png')

    # ---- (c) spectral residual ----
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for result in results:
        ax.plot(wavelengths, result['spectral_residual'], lw=1, alpha=0.75,
                label=result['label'])
    stacked = np.mean([r['spectral_residual'] for r in results], axis=0)
    ax.plot(wavelengths, stacked, 'k', lw=2.5, label='mean')
    ax.axhline(0, color='grey', lw=0.8)
    ax.set_xlabel('Wavelength (nm)')
    ax.set_ylabel('mean signed residual (observed - reconstructed)')
    ax.set_title('Spectral residual: bands the archetype set cannot reproduce')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    _save(fig, '2c_spectral_residual.png')

    # ---- summary table ----
    print(f"\n{'scene':<14}{'pixels':>10}{'median':>10}{'p90':>10}{'p99':>10}{'max':>10}")
    print('-' * 64)
    for result in results:
        r = result['residuals']
        print(f"{result['label']:<14}{len(r):>10,}{np.median(r):>10.4f}"
              f"{np.percentile(r, 90):>10.4f}{np.percentile(r, 99):>10.4f}"
              f"{r.max():>10.4f}")
    pooled = np.concatenate([r['residuals'] for r in results])
    print('-' * 64)
    print(f"{'ALL':<14}{len(pooled):>10,}{np.median(pooled):>10.4f}"
          f"{np.percentile(pooled, 90):>10.4f}{np.percentile(pooled, 99):>10.4f}"
          f"{pooled.max():>10.4f}")


# %% 3. per-scene composition

def plot_scene_radar(results, labels=None):
    '''
    Radar of each scene's mean abundance per archetype, divided by the largest
    mean any scene reaches on that axis.

    Scaling per axis rather than globally is what makes this readable: raw mean
    abundances all sit near 1/p and the polygons would be indistinguishable.
    After scaling, 1.0 means "the scene where this water type was most
    prevalent", so seasonal succession shows up as the polygon rotating.
    '''
    p = results[0]['abundances'].shape[0]
    names = labels or [f'AA_{k + 1}' for k in range(p)]

    means = np.array([r['abundances'].mean(axis=1) for r in results])  # (n, p)
    scaled = means / means.max(axis=0, keepdims=True)

    angles = np.linspace(0, 2 * np.pi, p, endpoint=False)
    closed = np.concatenate([angles, angles[:1]])

    fig, axes = plt.subplots(1, 2, figsize=(14, 7.5),
                             subplot_kw={'projection': 'polar'})
    colours = plt.cm.turbo(np.linspace(0, 1, len(results)))

    for i, result in enumerate(results):
        values = np.concatenate([scaled[i], scaled[i, :1]])
        axes[0].plot(closed, values, color=colours[i], lw=1.6, label=result['label'])
        axes[0].fill(closed, values, color=colours[i], alpha=0.06)
    axes[0].set_title('Mean abundance per scene,\nscaled by the per-archetype maximum',
                      pad=25)

    # the raw means too, since the scaled panel deliberately hides absolute level
    for i, result in enumerate(results):
        values = np.concatenate([means[i], means[i, :1]])
        axes[1].plot(closed, values, color=colours[i], lw=1.6)
        axes[1].fill(closed, values, color=colours[i], alpha=0.06)
    axes[1].set_title('Raw mean abundance\n(sums to 1 across axes)', pad=25)

    for axis in axes:
        axis.set_xticks(angles, names)
        axis.grid(alpha=0.4)
    # legend below rather than beside, where it would cover an axis label
    fig.legend(loc='lower center', ncol=min(5, len(results)), fontsize=8,
               bbox_to_anchor=(0.5, -0.04))
    _save(fig, '3a_scene_composition_radar.png')

    # ---- small multiples: ten overlaid polygons are unreadable ----
    columns = min(5, len(results))
    rows = -(-len(results) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(2.9 * columns, 3.2 * rows),
                             subplot_kw={'projection': 'polar'}, squeeze=False)
    reference = np.concatenate([scaled.mean(axis=0), scaled.mean(axis=0)[:1]])
    for i, result in enumerate(results):
        axis = axes[i // columns, i % columns]
        axis.plot(closed, reference, color='0.75', lw=1, ls='--')
        values = np.concatenate([scaled[i], scaled[i, :1]])
        axis.plot(closed, values, color=colours[i], lw=1.8)
        axis.fill(closed, values, color=colours[i], alpha=0.25)
        axis.set_title(result['label'], fontsize=10, pad=12)
        axis.set_xticks(angles, names, fontsize=7)
        axis.set_yticklabels([])
        axis.set_ylim(0, 1)
        axis.grid(alpha=0.4)
    for i in range(len(results), rows * columns):
        axes[i // columns, i % columns].axis('off')
    fig.suptitle('Scene composition, scaled per archetype '
                 '(dashed grey = mean across scenes)', y=1.01)
    _save(fig, '3c_scene_composition_small_multiples.png')

    # ---- table form ----
    print(f"\n{'scene':<14}" + ''.join(f'{n:>10}' for n in names)
          + '     (mean abundance; * = per-archetype max)')
    print('-' * (14 + 10 * p + 8))
    for i, result in enumerate(results):
        row = f"{result['label']:<14}"
        for k in range(p):
            star = '*' if np.isclose(scaled[i, k], 1.0) else ' '
            row += f'{means[i, k]:>9.3f}{star}'
        print(row)
    return means, scaled


def plot_simplex(results, labels=None, seed=0):
    '''
    Pixels placed inside the archetype polygon by their abundances.

    Each archetype is a vertex of a regular p-gon and a pixel sits at the
    abundance-weighted average of the vertices, so a pixel that is purely one
    archetype lands on that vertex and a mixture lands inside. This is the
    standard way to see whether the archetypes bound the data (points fill the
    polygon) or whether some vertex is unused (a corner stays empty).

    Note the projection is lossy for p > 3 -- distinct abundance vectors can map
    to the same point -- so read it for occupancy, not for precise position.
    '''
    p = results[0]['abundances'].shape[0]
    names = labels or [f'AA_{k + 1}' for k in range(p)]
    rng = np.random.default_rng(seed)

    # vertices on the unit circle, starting at the top and going clockwise so the
    # layout matches the radar plot
    angles = np.pi / 2 - np.linspace(0, 2 * np.pi, p, endpoint=False)
    vertices = np.column_stack([np.cos(angles), np.sin(angles)])

    A = np.concatenate([r['abundances'] for r in results], axis=1)
    if A.shape[1] > n_plot_samples * len(results):
        take = rng.choice(A.shape[1], size=n_plot_samples * len(results),
                          replace=False)
        A = A[:, take]
    points = A.T @ vertices
    dominant = A.argmax(axis=0)

    fig, ax = plt.subplots(figsize=(8, 8))
    # polygon edges plus every diagonal, as in a classic AA simplex figure
    for a in range(p):
        for b in range(a + 1, p):
            ax.plot(*zip(vertices[a], vertices[b]), color='0.85', lw=0.8, zorder=1)

    ax.add_patch(Polygon(vertices, closed=True, fill=False,
                         edgecolor='0.6', lw=1.2, zorder=2))
    colours = plt.cm.tab10(np.arange(p) % 10)
    for k in range(p):
        sel = dominant == k
        ax.scatter(points[sel, 0], points[sel, 1], s=4, alpha=0.5,
                   color=colours[k], label=names[k], zorder=3)
    ax.scatter(vertices[:, 0], vertices[:, 1], s=90, color='black', zorder=5)
    for k, (x, y) in enumerate(vertices):
        ax.annotate(names[k], (x, y), xytext=(x * 1.13, y * 1.13),
                    ha='center', va='center', fontsize=11, zorder=6)

    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('Pixels in archetype space\n(position = abundance-weighted '
                 'vertex average, colour = dominant archetype)', pad=28)
    ax.legend(loc='upper right', markerscale=3, fontsize=9)
    _save(fig, '3b_simplex.png')


# %% main

def cached_fit(scenes, cache_path=None, refit=False):
    '''
    Fit the archetypes, reusing a cached result when one exists.

    The fit takes about two minutes, which makes iterating on figure layout
    tedious; the endmembers are deterministic for a fixed scene set and seed, so
    caching them changes nothing about the result. Delete the file or pass
    refit=True after changing the data or any fit parameter.
    '''
    if cache_path is None:
        cache_path = os.path.join(figure_dir, 'archetype_fit.npz')

    if not refit and os.path.exists(cache_path):
        stored = np.load(cache_path, allow_pickle=True)
        if list(stored['scenes']) == list(scenes):
            print(f'[INFO] - reusing cached fit from {cache_path}')
            model = ie.BlindEDAA(M=10, T=30, K1=10, K2=10, AA_init=True)
            return (model, stored['endmembers'], stored['wavelengths'],
                    list(stored['used']))
        print('[INFO] - cached fit was for a different scene set, refitting')

    model, endmembers, wavelengths, used = ie.fit_archetypes(scenes)
    os.makedirs(figure_dir, exist_ok=True)
    np.savez(cache_path, endmembers=endmembers, wavelengths=wavelengths,
             used=np.array(used), scenes=np.array(scenes))
    return model, endmembers, wavelengths, used


def main(refit=False):
    scenes = sorted(f for f in os.listdir(aop_path) if f.endswith('_water.nc'))
    print(f'[INFO] - fitting archetypes on {len(scenes)} candidate scenes')
    model, endmembers, wavelengths, used = cached_fit(scenes, refit=refit)

    ie.shape_report(endmembers, wavelengths)
    names = [f"AA_{k + 1}" for k in range(endmembers.shape[1])]

    print(f'\n[INFO] - unmixing {len(used)} scenes')
    results = []
    for filename in used:
        A, residuals, valid_indices, spectral_residual, shape = scene_abundances(
            os.path.join(aop_path, filename), model, endmembers)
        results.append({
            'filename': filename,
            'label': scene_label(filename),
            'abundances': A,
            'residuals': residuals,
            'valid_indices': valid_indices,
            'spectral_residual': spectral_residual,
            'shape': shape,
            'constituents': load_constituents(filename),
        })
        print(f"  {results[-1]['label']}  {A.shape[1]:>8,} px  "
              f"median residual {np.median(residuals):.4f}  "
              f"constituents: {list(results[-1]['constituents']) or 'none'}")

    print('\n[1] archetype <-> constituent relationships')
    plot_constituent_relationships(results, names)

    print('\n[2] residuals')
    plot_residuals(results, wavelengths, names)

    print('\n[3] per-scene composition')
    plot_scene_radar(results, names)
    plot_simplex(results, names)

    print(f'\nfigures written to {figure_dir}')
    return results, endmembers, wavelengths


if __name__ == '__main__':
    main()
