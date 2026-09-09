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

Anything mapped goes through `regrid_to_roi` first. PACE OCI is a pushbroom
swath: its arrays are indexed by scan line and detector pixel, which is neither
north-up nor the same geometry twice, so a raw `imshow` of an abundance map is
upside down and not comparable between scenes. Regridding onto the shared
`config.roi_box` lon/lat raster fixes both at once.
'''

# %% imports
import os

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.patches import Polygon
from scipy.stats import spearmanr

import config
from interpret_endmembers import pool_constituents

# %% configuration

figure_dir = config.figure_dir
figure_dpi = config.figure_dpi

# One A0 poster column. Figures are authored at their final printed width, so a
# font size set here is the size it prints at -- no hidden rescaling.
column_width_in = config.column_width_in

# Okabe-Ito, a qualitative colourblind-safe set. A sequential map like viridis
# reads as an ordering the archetypes do not have, and its dark end leaves the
# first two indistinguishable; this also keeps red and green off the same
# figure, which the conference poster guidelines ask for.
archetype_colours = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#56B4E9',
                     '#D55E00', '#F0E442', '#000000']

# pixels drawn per scene for the scatter/simplex figures -- plotting millions of
# points produces an unreadable blob and a very large file
n_plot_samples = 4000


def archetype_names(p, labels=None):
    '''
    Display names for p archetypes: an explicit `labels`, else the poster names
    in config, else AA_1 ... AA_p.

    Centralised because a figure titled "AA_2" and a caption calling the same
    thing "clear water" is how a poster loses its reader. config.archetype_names
    is only used when its length matches the fit, so changing n_components
    cannot silently mislabel every panel.
    '''
    if labels is not None:
        return list(labels)
    configured = getattr(config, 'archetype_names', None)
    if configured and len(configured) == p:
        return list(configured)
    return [f'AA_{k + 1}' for k in range(p)]


def archetype_short_names(p):
    '''Names for panels too narrow for the full label, else the full names.'''
    configured = getattr(config, 'archetype_short_names', None)
    if configured and len(configured) == p:
        return list(configured)
    return archetype_names(p)


def _names(results, labels):
    '''Archetype names for a results list.'''
    return archetype_names(results[0]['abundances'].shape[0], labels)


def apply_poster_style():
    '''
    Font sizes in printed points, for figures placed at `column_width_in`.

    Matplotlib's defaults assume a figure shrunk into a paper column; on an A0
    poster the same figure is read from a metre away, where a 10 pt tick label
    is unreadable. Call once before building poster figures.
    '''
    plt.rcParams.update({
        'font.size': 14,
        'axes.titlesize': 18,
        'axes.labelsize': 16,
        'xtick.labelsize': 13,
        'ytick.labelsize': 13,
        'legend.fontsize': 13,
        'figure.titlesize': 20,
        'axes.linewidth': 1.2,
        'lines.linewidth': 2.2,
        'savefig.dpi': figure_dpi,
    })


def save_figure(fig, name, dpi=None):
    '''Write one figure to figure_dir. Accepts None, which plot functions return
    when there was nothing to draw.'''
    if fig is None:
        return None
    os.makedirs(figure_dir, exist_ok=True)
    path = os.path.join(figure_dir, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=figure_dpi if dpi is None else dpi, bbox_inches='tight')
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

    fig, axes = plt.subplots(1, len(present),
                             figsize=(column_width_in, 0.45 * column_width_in),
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

    fig, ax = plt.subplots(figsize=(column_width_in, 0.58 * column_width_in))
    im = ax.imshow(rho, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    # the per-column n belongs in the caption, not stacked under every tick --
    # at poster size it doubled the label height and pushed the cells small
    ax.set_xticks(range(len(present)), present, rotation=20, ha='right')
    ax.set_yticks(range(p), names)
    for k in range(p):
        for j in range(len(present)):
            ax.text(j, k, f'{rho[k, j]:+.2f}', ha='center', va='center',
                    color='white' if abs(rho[k, j]) > 0.5 else 'black',
                    fontsize=15, fontweight='bold')
    ax.set_title('Spearman $\\rho$: archetype abundance vs PACE products')
    fig.colorbar(im, ax=ax, label='$\\rho$')
    return fig

def plot_endmember_overlay(components, wavelengths, labels=None):
    '''
    All p archetype spectra on one pair of axes.

    One panel per archetype makes the reader compare five separately-scaled
    y-axes from memory, which is exactly the comparison the figure exists to
    support -- where the archetypes cross, which is bluest, which carries the
    green shoulder. Overlaid on a shared axis that is one glance.

    `components` is (p, n_bands), i.e. endmembers.T as run_edaa passes it.
    '''
    p = components.shape[0]
    names = archetype_names(p, labels)
    colours = [archetype_colours[k % len(archetype_colours)] for k in range(p)]

    fig, ax = plt.subplots(figsize=(column_width_in, 0.55 * column_width_in))
    for k in range(p):
        ax.plot(wavelengths, components[k], color=colours[k], label=names[k])
    ax.set_xlabel('Wavelength (nm)')
    ax.set_ylabel('Normalised Rrs')
    ax.set_title('Archetype spectra')
    ax.grid(alpha=0.3)
    ax.margins(x=0.01)
    ax.legend(frameon=False, loc='upper right')
    return fig


# %% 2. maps

# Degrees per grid cell of the regridded rasters, ~2.2 km in latitude.
#
# Coarser than PACE OCI's ~1.2 km nadir pixel, and deliberately so. At 0.01 deg
# the cells outnumber the swath pixels that land in them -- 88,827 painted cells
# from 38,053 pixels for the 2025-02-05 Baltic scene -- so the maps came out
# stippled with unpainted cells between painted ones, which at poster size read
# as missing data. Away from nadir the ground pixel is well over 2 km anyway, so
# the finer grid was resolution the data did not have.
grid_spacing = 0.02

# Cells further than this (in grid cells) from any swath pixel stay NaN. Without
# it nearest-neighbour fills the whole ROI box from the swath edge, painting
# abundance over ocean the granule never saw.
max_fill_distance = 2.0


def roi_grid(roi_box=None, spacing=grid_spacing):
    '''
    Regular lon/lat grid over `roi_box`, as (lon_edges, lat_edges).

    Defaults to config.roi_box rather than config.roi_box: roi_box is the
    ingest crop, and the granules kept reach outside it, so gridding on it
    would drop unmixed pixels off the edge of the map.

    Edges rather than centres, because imshow's `extent` is in edges and a
    half-cell offset is exactly the kind of error that never looks wrong.
    '''
    lon_min, lon_max, lat_min, lat_max = roi_box or config.roi_box
    return (np.arange(lon_min, lon_max + spacing, spacing),
            np.arange(lat_min, lat_max + spacing, spacing))


def regrid_to_roi(values, latitude, longitude, roi_box=None, spacing=grid_spacing):
    '''
    Resample swath-indexed `values` onto the regular ROI lon/lat grid.

    `values` is (n_lines, n_pixels) or (n_lines, n_pixels, k); `latitude` and
    `longitude` are the granule's per-pixel geolocation, same leading shape.
    Returns (regridded, extent) where extent is the (lon0, lon1, lat0, lat1)
    tuple imshow needs, and the raster is north-up: row 0 is the *northern* edge.

    Binned-average rather than interpolated. PACE pixels are ~1.2 km and the
    grid is ~1.1 km, so most cells take one pixel and the rest average the two
    or three that overlap -- which is what the bowtie oversampling at swath edge
    should do. Interpolating would instead smear real spatial structure, and the
    abundances are already a per-pixel quantity we do not want smoothed.

    Cells no swath pixel landed in are NaN, then filled from their nearest
    populated neighbour but only within `max_fill_distance` cells, which closes
    the sub-pixel gaps the binning leaves without extrapolating into ocean the
    granule never covered.
    '''
    from scipy.ndimage import distance_transform_edt

    lon_edges, lat_edges = roi_grid(roi_box, spacing)
    n_lon, n_lat = len(lon_edges) - 1, len(lat_edges) - 1

    squeeze = values.ndim == 2
    stack = values[:, :, None] if squeeze else values
    k = stack.shape[2]

    lat_flat = np.asarray(latitude).ravel()
    lon_flat = np.asarray(longitude).ravel()
    flat = stack.reshape(-1, k)

    # np.digitize would put out-of-range points in the edge bins rather than
    # dropping them, stacking every pixel outside the ROI onto its border
    col = np.floor((lon_flat - lon_edges[0]) / spacing).astype(int)
    row = np.floor((lat_flat - lat_edges[0]) / spacing).astype(int)
    inside = ((col >= 0) & (col < n_lon) & (row >= 0) & (row < n_lat)
              & np.isfinite(lat_flat) & np.isfinite(lon_flat))

    out = np.full((n_lat, n_lon, k), np.nan)
    if inside.any():
        cell = row[inside] * n_lon + col[inside]
        block = flat[inside]
        # one bincount pass per band: sum of the finite values and how many
        # there were, so NaN pixels neither contribute nor count
        for j in range(k):
            band = block[:, j]
            good = np.isfinite(band)
            if not good.any():
                continue
            total = np.bincount(cell[good], weights=band[good], minlength=n_lat * n_lon)
            count = np.bincount(cell[good], minlength=n_lat * n_lon)
            with np.errstate(invalid='ignore'):
                mean = np.where(count > 0, total / np.maximum(count, 1), np.nan)
            out[:, :, j] = mean.reshape(n_lat, n_lon)

        # close sub-pixel gaps: nearest populated cell, but only nearby. The
        # coverage mask is shared across bands so every panel gets the same
        # footprint -- a per-band mask would give each archetype a different
        # outline for what is one granule.
        covered = (np.bincount(cell, minlength=n_lat * n_lon)
                   .reshape(n_lat, n_lon) > 0)
        if covered.any() and not covered.all():
            distance, (src_r, src_c) = distance_transform_edt(
                ~covered, return_indices=True)
            fill = (~covered) & (distance <= max_fill_distance)
            out[fill] = out[src_r[fill], src_c[fill]]

    # rows were built south-to-north; flip so row 0 is north, matching how
    # imshow draws an array and how a map is read
    out = out[::-1]
    if squeeze:
        out = out[:, :, 0]
    return out, (lon_edges[0], lon_edges[-1], lat_edges[0], lat_edges[-1])


def _tick_values(low, high, target=5):
    '''
    Whole-degree graticule ticks spanning [low, high], about `target` of them,
    on a 1/2/5/10 step so the labels stay round numbers.
    '''
    span = high - low
    for step in (1, 2, 5, 10, 15, 20):
        if span / step <= target:
            break
    first = np.ceil(low / step) * step
    ticks = np.arange(first, high + step / 2, step)
    # keep them inside the box: a tick past the edge draws no line, and cartopy
    # then has nothing to hang its label on
    return ticks[(ticks >= low) & (ticks <= high)]


def map_projection(roi_box=None):
    '''
    Projection for the ROI: Lambert Conformal Conic normally, Mercator for a
    box much wider than it is tall.

    The conic is the standard choice for a mid-latitude region, and at 53-66N
    the difference from plate carree is the difference between a recognisable
    Baltic and a stretched one. But its parallels curve, and over a very wide
    box -- the Mediterranean ROI spans 42 degrees of longitude against 16 of
    latitude -- they bow away from the left edge hard enough that cartopy can
    find nowhere to anchor a latitude label, and silently draws none. Mercator
    keeps parallels straight and horizontal, so the graticule stays labelable;
    across 16 degrees of latitude its area distortion is mild.
    '''
    lon_min, lon_max, lat_min, lat_max = roi_box or config.roi_box
    if (lon_max - lon_min) > 2.0 * (lat_max - lat_min):
        return ccrs.Mercator(central_longitude=0.5 * (lon_min + lon_max),
                             min_latitude=lat_min, max_latitude=lat_max)
    return ccrs.LambertConformal(
        central_longitude=0.5 * (lon_min + lon_max),
        central_latitude=0.5 * (lat_min + lat_max),
        standard_parallels=(lat_min + (lat_max - lat_min) / 6,
                            lat_max - (lat_max - lat_min) / 6))


def map_row_height_in(roi_box=None, cols=3, width_in=None):
    """
    Figure height per row of map panels, so the panels come out roughly square
    on the page rather than letterboxed.

    A fixed fraction of the figure width only works while the ROI happens to be
    about as tall as it is wide. The Baltic box is 21 x 13 degrees, and at this
    latitude a degree of longitude is about half a degree of latitude on the
    ground, so a fixed factor leaves dead space above and below the panels.

    Scales by the ROI's true aspect on the ground -- degrees of longitude
    shortened by cos(lat) -- with head-room added for the panel title.
    """
    lon_min, lon_max, lat_min, lat_max = roi_box or config.roi_box
    width_in = width_in or column_width_in
    mid = np.radians(0.5 * (lat_min + lat_max))
    ground_aspect = (lat_max - lat_min) / ((lon_max - lon_min) * np.cos(mid))
    return (width_in / cols) * ground_aspect + 0.55


def setup_map_axis(axis, roi_box=None, labels=False):
    '''
    Coastlines, land fill and a graticule on a GeoAxes, clipped to the ROI.

    Land and sea are both painted explicitly. Cartopy leaves the axes
    background showing through wherever no feature is drawn, so filling only
    one of the two gives a figure where the *unfilled* one is whatever colour
    the style happens to set -- which reads as land and sea swapped.

    Land sits under the abundances and sea under that: the maps only cover
    water the granule saw, so the coastline is what tells a reader which sea
    they are looking at and which gaps are cloud. 50m rather than 110m -- at
    Baltic scale the coarse set loses the Danish straits and the Gulf of
    Finland entirely.
    '''
    lon_min, lon_max, lat_min, lat_max = roi_box or config.roi_box
    axis.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
    # The sea goes on as the axes background rather than as cfeature.OCEAN:
    # the ROI includes inland water and the Baltic's more intricate coast, which
    # the 50m OCEAN polygons do not fully cover, leaving bare patches that read
    # as land. Painting the whole axes sea-coloured and putting LAND on top
    # cannot leave a gap anywhere.
    axis.set_facecolor('#dbe7f0')
    axis.add_feature(cfeature.LAND.with_scale('50m'), facecolor='0.88', zorder=1)
    axis.coastlines('50m', linewidth=0.6, color='0.45', zorder=3)

    # `labels` is off by default. Turning it on for one panel of a grid makes
    # that panel a different size from its neighbours, and constrained layout
    # pays for the difference out of the adjacent panel's title -- so use it on
    # standalone map figures, not on one panel of a multi-panel grid.
    gridlines = axis.gridlines(draw_labels=labels, linewidth=0.4, color='0.6',
                               alpha=0.5, linestyle=':', zorder=4)
    if labels:
        # bottom and left only, and never inline -- on a conic axes cartopy
        # defaults to placing longitude labels *inside* the map
        gridlines.top_labels = gridlines.right_labels = False
        gridlines.x_inline = gridlines.y_inline = False
        gridlines.rotate_labels = False
        gridlines.xlabel_style = gridlines.ylabel_style = {'size': 10}
        # Pin the graticule to whole degrees spanning the ROI. On a conic
        # projection the parallels curve, so cartopy's automatic locator can
        # decide a latitude line never meets the left edge and silently drop
        # its label -- which is what a wide box like the Mediterranean's does.
        gridlines.xlocator = mticker.FixedLocator(
            _tick_values(lon_min, lon_max))
        gridlines.ylocator = mticker.FixedLocator(
            _tick_values(lat_min, lat_max))

    return axis


# %% 3. residuals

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
    fig, ax = plt.subplots(figsize=(column_width_in, 0.47 * column_width_in))
    for result in results:
        ax.plot(wavelengths, result['spectral_residual'], lw=1.4, alpha=0.7,
                label=result['label'])
    stacked = np.mean([r['spectral_residual'] for r in results], axis=0)
    ax.plot(wavelengths, stacked, 'k', lw=4, label='mean', zorder=5)
    ax.axhline(0, color='grey', lw=0.8)
    ax.set_xlabel('Wavelength (nm)')
    ax.set_ylabel('mean signed residual')
    ax.set_title('Spectral residual')
    ax.grid(alpha=0.3)
    # outside the axes: ten scene curves plus the mean covered the 550 nm peak,
    # which is the feature the panel exists to show
    ax.legend(ncol=1, loc='upper left', bbox_to_anchor=(1.01, 1.0),
              frameon=False)
    return fig


# %% 4. per-scene composition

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
    fig, axes = plt.subplots(rows, columns,
                             figsize=(column_width_in,
                                      0.3 * column_width_in * rows),
                             subplot_kw={'projection': 'polar'}, squeeze=False,
                             layout='constrained')
    reference = np.concatenate([scaled.mean(axis=0), scaled.mean(axis=0)[:1]])
    for i, result in enumerate(results):
        axis = axes[i // columns, i % columns]
        axis.plot(closed, reference, color='0.75', lw=1, ls='--')
        values = np.concatenate([scaled[i], scaled[i, :1]])
        axis.plot(closed, values, color=colours[i], lw=1.8)
        axis.fill(closed, values, color=colours[i], alpha=0.25)
        axis.set_title(result['label'], fontsize=15, pad=14)
        # only the AA-n prefix fits round a small radar; the full name is in the
        # legend of the archetype-spectra panel
        axis.set_xticks(angles, [n.split()[0] for n in names], fontsize=11)
        axis.set_yticklabels([])
        axis.set_ylim(0, 1)
        axis.grid(alpha=0.4)
    for i in range(len(results), rows * columns):
        axes[i // columns, i % columns].axis('off')
    fig.suptitle('Scene composition, scaled per archetype \n'
                 '(dashed grey = mean across scenes)', y=1.01)
    return fig
