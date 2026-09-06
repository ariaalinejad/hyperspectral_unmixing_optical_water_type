'''
Plot functions for the fitted optical water types.

Pure plotting: every function here takes the `results` list that run_edaa.py has
already built and returns a matplotlib figure. Nothing in this module reads a
granule, unmixes a scene or fits anything -- run_edaa.py owns all of that, so
the figures always describe exactly the fit and the pixels it produced.

Three groups of figures:

1. What is each archetype made of?  Correlation heatmap, per-archetype
   constituent distributions, and abundance-vs-constituent density plots.
   Because reflectance mixes nonlinearly the archetypes are water *types*
   rather than constituent spectra, so their meaning is recovered by asking
   what each type covaries with.

2. Where does the model fail?  Per-pixel reconstruction residual, mapped
   spatially, summarised per scene, and broken down by wavelength. A spatially
   structured residual means a water type is missing from the set; a
   wavelength-structured one means the archetypes cannot reproduce a spectral
   feature.

3. How does composition vary between scenes?  Radar plots of each scene's mean
   abundance per archetype, plus a simplex plot showing where individual pixels
   sit inside the archetype polygon.
'''

# %% imports
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon
from scipy.stats import spearmanr

import config
from interpret_endmembers import pool_constituents

# %% configuration

figure_dir = config.figure_dir

# pixels drawn per scene for the scatter/simplex figures -- plotting millions of
# points produces an unreadable blob and a very large file
n_plot_samples = 4000


def _names(results, labels):
    '''Archetype names, defaulting to AA_1 ... AA_p.'''
    p = results[0]['abundances'].shape[0]
    return labels or [f'AA_{k}' for k in range(p)]


def save_figure(fig, name):
    '''Write one figure to figure_dir. Accepts None, which plot functions return
    when there was nothing to draw.'''
    if fig is None:
        return None
    os.makedirs(figure_dir, exist_ok=True)
    path = os.path.join(figure_dir, name)
    fig.savefig(path, dpi=110, bbox_inches='tight')
    print(f'  wrote {path}')
    return path


# %% 1. archetype <-> constituent relationships

def plot_constituent_violins(results, labels=None):
    '''
    Each constituent's distribution grouped by the archetype dominating the pixel.

    Answers "if a pixel is classified as OWT k, what is its chlorophyll?" in the
    units a user actually cares about, which the correlation heatmap cannot.
    '''
    pooled = pool_constituents(results)
    if not pooled:
        return None

    present = list(pooled)
    names = _names(results, labels)
    p = len(names)

    fig, axes = plt.subplots(1, len(present), figsize=(3.2 * len(present), 4.2),
                             squeeze=False)
    for j, label in enumerate(present):
        axis = axes[0, j]
        A, values = pooled[label]
        dominant = A.argmax(axis=0)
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
    return fig


def plot_constituent_heatmap(rho, present, counts, labels=None):
    '''
    Spearman rho of every archetype against every constituent -- the summary view.

    Takes the correlations from interpret_endmembers.correlate_archetypes()
    rather than recomputing them, so the heatmap and the printed labels can never
    disagree. Returns None when no constituent granule matched.
    '''
    if rho is None:
        print('  no constituent granules matched; skipping')
        return None

    p = rho.shape[0]
    names = labels or [f'AA_{k + 1}' for k in range(p)]

    fig, ax = plt.subplots(figsize=(1.6 * len(present) + 3, 0.7 * p + 3))
    im = ax.imshow(rho, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    ax.set_xticks(range(len(present)),
                  [f'{c}\nn={n:,}' for c, n in zip(present, counts)], fontsize=8)
    ax.set_yticks(range(p), names)
    for k in range(p):
        for j in range(len(present)):
            ax.text(j, k, f'{rho[k, j]:+.2f}', ha='center', va='center',
                    color='white' if abs(rho[k, j]) > 0.5 else 'black', fontsize=9)
    ax.set_title('Spearman rho: archetype abundance vs retrieved constituent\n'
                 f'(shares are fractions of the absorption / backscatter budget '
                 f'at {config.constituent_wavelength:.0f} nm)')
    fig.colorbar(im, ax=ax, label='rho')
    return fig

# %% 2. residuals

def residual_scale(results, percentile=99):
    '''
    One residual colour limit shared by every scene -- without it each scene is
    normalised to its own worst pixel and they cannot be compared.
    '''
    return np.percentile(np.concatenate([r['residuals'] for r in results]), percentile)


def plot_spectral_residual(results, wavelengths):
    '''
    Mean signed residual against wavelength, per scene and pooled.

    Structure here means a spectral feature the archetype set cannot form at all.
    Signed rather than absolute, so over- and under-shoot stay distinguishable.
    '''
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
    return fig


# %% 3. per-scene composition

def _scene_means(results):
    '''
    Mean abundance per scene (n, p), raw and scaled by each archetype's maximum,
    plus the polar angles and their closed form for the radar plots.

    Scaling per axis is what makes the radars readable: raw mean abundances all
    sit near 1/p and the polygons would be indistinguishable. After scaling, 1.0
    means "the scene where this water type was most prevalent".
    '''
    p = results[0]['abundances'].shape[0]
    means = np.array([r['abundances'].mean(axis=1) for r in results])
    scaled = means / means.max(axis=0, keepdims=True)
    angles = np.linspace(0, 2 * np.pi, p, endpoint=False)
    return means, scaled, angles, np.concatenate([angles, angles[:1]])


def plot_scene_small_multiples(results, labels=None):
    '''
    One small radar per scene, since ten overlaid polygons are unreadable.

    The dashed grey reference is the mean across scenes, so a scene's departure
    from typical composition is visible without cross-referencing the others.
    '''
    names = _names(results, labels)
    _, scaled, angles, closed = _scene_means(results)
    colours = plt.cm.turbo(np.linspace(0, 1, len(results)))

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
    return fig
