'''
Plotting and printing functions that are not currently in use.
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


def plot_constituent_density(results, rho, present, labels=None):
    '''
    Each archetype against the one constituent it tracks most strongly, as a 2D
    density -- which shows whether a correlation is a real trend or an artefact
    of a few extreme pixels.
    '''
    pooled = pool_constituents(results)
    if not pooled or rho is None:
        return None

    names = _names(results, labels)
    p = rho.shape[0]

    fig, axes = plt.subplots(1, p, figsize=(3.2 * p, 3.6), squeeze=False)
    for k in range(p):
        axis = axes[0, k]
        j = int(np.nanargmax(np.abs(rho[k])))     # the constituent it tracks best
        label = present[j]
        A, values = pooled[label]
        good = np.isfinite(values) & (values > 0)
        axis.hexbin(A[k, good], np.log10(values[good]),
                    gridsize=45, bins='log', cmap='viridis', mincnt=1)
        axis.set_xlabel(f'{names[k]} abundance')
        axis.set_ylabel(f'log10({label})' if k == 0 else '')
        axis.set_title(f'{names[k]} vs {label}\nrho = {rho[k, j]:+.2f}', fontsize=10)
        axis.grid(alpha=0.3)
    fig.suptitle('Each archetype against the constituent it tracks most strongly')
    return fig


def _binned_trend(x, y, n_bins):
    """
    Median of `y` in equal-count bins of `x`, with the quartiles.

    Quantile bins rather than equal-width ones: abundances pile up near zero, so
    equal-width bins would estimate the high-abundance end from a handful of
    points. Bins holding fewer than 20 points are dropped.

    Returns (centres, median, q25, q75).
    """
    edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        return (np.array([]),) * 4
    index = np.clip(np.digitize(x, edges[1:-1]), 0, len(edges) - 2)

    centres, median, q25, q75 = [], [], [], []
    for b in range(len(edges) - 1):
        sel = index == b
        if sel.sum() < 20:
            continue
        centres.append(np.median(x[sel]))
        low, mid, high = np.percentile(y[sel], [25, 50, 75])
        median.append(mid); q25.append(low); q75.append(high)
    return (np.array(centres), np.array(median), np.array(q25), np.array(q75))


def plot_abundance_constituent_grid(results, labels=None, n_bins=24):
    """
    Every archetype against every constituent, one panel each, with a
    binned-median trend line so the *form* of the covariation is visible.

    The y axis is log10(constituent), so a genuinely linear relationship is
    already curved in these coordinates. Each panel therefore also carries the
    dashed least-squares straight line fitted in linear space and drawn through
    the same log transform: departure from the dashed line is the nonlinearity.

    Titles give Spearman rho (monotonicity) beside Pearson r (linearity), so a
    large |rho| next to a small |r| is the other signature of nonlinearity.

    Returns (grid_fig, overlaid_trend_fig).
    """
    pooled = pool_constituents(results)
    if not pooled:
        print('  no constituent granules matched; skipping')
        return None, None

    present = list(pooled)
    names = _names(results, labels)
    p = len(names)

    # deliberately not sharing x: each archetype occupies a different slice of
    # the abundance range, and a shared axis squeezes the narrow ones flat
    fig, axes = plt.subplots(p, len(present), squeeze=False,
                             figsize=(3.4 * len(present), 2.9 * p))
    trends = {}
    for j, label in enumerate(present):
        A, values = pooled[label]
        # log10 needs strictly positive; the retrievals do return zeros and fills
        good = np.isfinite(values) & (values > 0)
        log_values = np.log10(values[good])

        for k in range(p):
            axis = axes[k, j]
            a = A[k, good]

            axis.hexbin(a, log_values, gridsize=40, bins='log',
                        cmap='Greys', mincnt=1)

            centres, median, q25, q75 = _binned_trend(a, log_values, n_bins)
            if len(centres):
                axis.fill_between(centres, q25, q75, color='tab:orange', alpha=0.22)
                axis.plot(centres, median, color='tab:orange', lw=2,
                          marker='o', ms=3)
                trends[(k, label)] = (centres, median)

            slope, intercept = np.polyfit(a, values[good], 1)
            grid = np.linspace(a.min(), a.max(), 100)
            predicted = slope * grid + intercept
            positive = predicted > 0
            axis.plot(grid[positive], np.log10(predicted[positive]),
                      color='tab:blue', lw=1.4, ls='--')

            rho = spearmanr(a, log_values).statistic
            r = np.corrcoef(a, log_values)[0, 1]
            axis.set_title(f'rho {rho:+.2f}   r {r:+.2f}', fontsize=8, pad=3)
            axis.grid(alpha=0.25)
            axis.tick_params(labelsize=8)
            if j == 0:
                axis.set_ylabel(f'{names[k]}\nlog10(constituent)', fontsize=9)
            if k == p - 1:
                axis.set_xlabel('abundance', fontsize=9)
            if k == 0:
                axis.text(0.5, 1.28, label, transform=axis.transAxes,
                          ha='center', fontsize=12, fontweight='bold')

    fig.suptitle('Each archetype against each constituent  '
                 '(orange: binned median + IQR, dashed blue: linear fit)',
                 y=1.005)
    fig.tight_layout()
    grid_fig = fig

    # the trend lines alone, overlaid, so archetypes can be compared
    fig, axes = plt.subplots(1, len(present), squeeze=False,
                             figsize=(3.9 * len(present), 3.8))
    colours = plt.cm.tab10(np.arange(p) % 10)
    for j, label in enumerate(present):
        axis = axes[0, j]
        for k in range(p):
            if (k, label) not in trends:
                continue
            centres, median = trends[(k, label)]
            axis.plot(centres, median, color=colours[k], lw=2, label=names[k])
        axis.set_title(label)
        axis.set_xlabel('abundance')
        axis.set_ylabel('log10(constituent)' if j == 0 else '')
        axis.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Binned-median response curves, archetypes overlaid per constituent')
    fig.tight_layout()
    return grid_fig, fig


# %% 2. residuals

def residual_scale(results, percentile=99):
    '''
    One residual colour limit shared by every scene -- without it each scene is
    normalised to its own worst pixel and they cannot be compared.
    '''
    return np.percentile(np.concatenate([r['residuals'] for r in results]), percentile)


def plot_residual_maps(results):
    '''
    Per-pixel reconstruction residual, mapped in place, one panel per scene.

    Spatial structure here means a water type is missing from the archetype set:
    the model fails in a coherent region rather than at scattered pixels.
    '''
    n = len(results)
    columns = min(4, n)
    rows = -(-n // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(4 * columns, 4.2 * rows),
                             squeeze=False)
    high = residual_scale(results)
    for i, result in enumerate(results):
        axis = axes[i // columns, i % columns]
        im = axis.imshow(np.ma.masked_invalid(result['residual_map']),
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
    return fig


def plot_residual_by_scene(results):
    '''Residual distribution per scene: box plot beside the cumulative curves.'''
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
    return fig


def print_residual_table(results):
    '''Per-scene residual quantiles, plus a pooled row.'''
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


def plot_scene_radar(results, labels=None):
    '''Scaled and raw mean abundance per scene, as overlaid radar polygons.'''
    names = _names(results, labels)
    means, scaled, angles, closed = _scene_means(results)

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
    fig.legend(loc='lower center', ncol=min(5, len(results)), fontsize=8,
               bbox_to_anchor=(0.5, -0.04))
    return fig


def print_composition_table(results, labels=None):
    '''Mean abundance per scene in table form, starring each archetype's peak scene.'''
    names = _names(results, labels)
    p = len(names)
    means, scaled, _, _ = _scene_means(results)

    print(f"\n{'scene':<14}" + ''.join(f'{n:>10}' for n in names)
          + '     (mean abundance; * = per-archetype max)')
    print('-' * (14 + 10 * p + 8))
    for i, result in enumerate(results):
        row = f"{result['label']:<14}"
        for k in range(p):
            star = '*' if np.isclose(scaled[i, k], 1.0) else ' '
            row += f'{means[i, k]:>9.3f}{star}'
        print(row)


def plot_simplex(results, labels=None, seed=0):
    '''
    Pixels placed inside the archetype polygon by their abundances.

    Each archetype is a vertex of a regular p-gon and a pixel sits at the
    abundance-weighted average of the vertices, so a pure pixel lands on a vertex
    and a mixture lands inside. This shows whether the archetypes bound the data
    (points fill the polygon) or whether some vertex is unused.

    The projection is lossy for p > 3 -- distinct abundance vectors can map to
    the same point -- so read it for occupancy, not for precise position.
    '''
    names = _names(results, labels)
    p = len(names)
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
    return fig
