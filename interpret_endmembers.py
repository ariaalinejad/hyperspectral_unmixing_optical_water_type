'''
Physical interpretation of the EDAA archetypes.

Archetypal analysis on Rrs returns optical water *types*, not constituent
spectra, and it cannot do otherwise: reflectance is a nonlinear function of
concentration (roughly b_b / (a + b_b)), whereas mixing is linear in the
inherent optical properties. So an archetype will never look like a CDOM
exponential no matter how the solver is tuned.

What we can do is say what each archetype is *made of*, by asking which
retrieved constituent its abundance map tracks. NASA publishes those retrievals
in the IOP and BGC suites at the same granule timestamps as the AOP Rrs, so
every archetype can be labelled against co-located quantities without extra
assumptions.

Nothing here loads a granule or unmixes a scene: run_edaa.py does that and
passes in its `results`, so the labels always describe the fit that produced
the abundance maps. The same correlations feed both the printed table and
visualize_owt's heatmap, so the two can never disagree.
'''

# %% imports
import re

import numpy as np
from scipy.stats import spearmanr

import config

# %% configuration

# scenes with fewer overlapping Rrs+constituent pixels than this are left out of
# a constituent's pool; they still get abundance maps and residuals
min_constituent_pixels = 1000


# %% pooling

def pool_constituents(results):
    """
    Pool abundances and constituents over scenes, as label -> (abundance
    (p, N_label), values (N_label,)).

    Paired per label rather than sharing one abundance matrix, because a scene
    only contributes to a constituent if its IOP/BGC granule matched -- pooling
    abundances over every scene and constituents over the matched ones lines up
    two different pixel sets and silently mis-associates them.
    """
    pooled = {}
    # labels as they appear in the results, so derived quantities are covered too
    for label in dict.fromkeys(l for r in results for l in r['constituents']):
        matched = [r for r in results
                   if label in r['constituents']
                   and np.isfinite(r['constituents'][label][r['valid_indices']]
                                   ).sum() >= min_constituent_pixels]
        if not matched:
            continue
        pooled[label] = (
            np.concatenate([r['abundances'] for r in matched], axis=1),
            # constituent arrays are full-scene, so index down to unmixed pixels
            np.concatenate([r['constituents'][label][r['valid_indices']]
                            for r in matched]),
        )
    return pooled


# %% archetype diagnostics

def shape_report(E, wavelengths):
    '''
    Per-endmember band-ratio diagnostics, as a list of dicts.

    Rrs(443)/Rrs(555) is the standard clear-water index -- high for blue
    oligotrophic water, falling as chlorophyll and sediment green the water.
    Rrs(670)/Rrs(555) picks out water that stays bright in the red, meaning
    suspended sediment or a heavy bloom.
    '''
    i443, i555, i670 = (int(np.argmin(np.abs(wavelengths - t)))
                        for t in (443.0, 555.0, 670.0))
    out = []
    for k in range(E.shape[1]):
        e = E[:, k]
        out.append({
            'component': k,
            'peak_nm': float(wavelengths[int(np.argmax(e))]),
            'Rrs443/555': float(e[i443] / e[i555]) if e[i555] > 0 else np.inf,
            'Rrs670/555': float(e[i670] / e[i555]) if e[i555] > 0 else np.inf,
        })
    return out


def correlate_archetypes(results):
    '''
    Spearman rho of every archetype's abundance against every constituent.

    Rank correlation rather than Pearson because the abundance-to-concentration
    relationship is monotonic but not linear -- we only care which constituent
    an archetype tracks, not the functional form.

    Returns (rho (p, c), present (c labels), counts (pixels behind each column)),
    or (None, [], []) if no constituent granule matched.
    '''
    pooled = pool_constituents(results)
    if not pooled:
        return None, [], []

    present = list(pooled)
    p = results[0]['abundances'].shape[0]

    # per column, only the pixels with a finite retrieval actually enter rho
    rho = np.full((p, len(present)), np.nan)
    counts = []
    for j, label in enumerate(present):
        A, values = pooled[label]
        good = np.isfinite(values)
        counts.append(int(good.sum()))
        for k in range(p):
            rho[k, j] = spearmanr(A[k, good], values[good]).statistic
    return rho, present, counts


# %% labelling

def _readable(label):
    '''`aph/a (phyto)` -> `phyto`; anything without a parenthetical is kept as is.'''
    match = re.search(r'\(([^)]*)\)', label)
    return match.group(1) if match else label


def label_archetypes(rho, present, shapes, threshold=0.3):
    '''
    Name each archetype from the constituent it tracks most strongly, falling
    back to its band-ratio shape when nothing correlates.

    A component that correlates with nothing is a sign that n_components is set
    higher than the scenes support -- it is describing noise, not a water type.
    '''
    labels = []
    for k, shape in enumerate(shapes):
        ranked = sorted(zip(present, rho[k]) if rho is not None else [],
                        key=lambda item: -abs(item[1]))
        best, best_r = ranked[0] if ranked else (None, 0.0)

        # a component tracking several constituents at once is not any one of
        # them -- that is turbid water, where everything covaries
        high = [(n, r) for n, r in ranked if r >= threshold]
        if len(high) >= 3 and shape['Rrs670/555'] > 0.35:
            labels.append('turbid -- all constituents high ('
                          + ', '.join(f'{_readable(n)} {r:+.2f}' for n, r in high)
                          + ')')
        elif best is not None and abs(best_r) >= threshold:
            direction = 'high' if best_r > 0 else 'low'
            labels.append(f'{direction} {_readable(best)} (rho={best_r:+.2f})')
        elif shape['Rrs443/555'] > 3:
            labels.append('oligotrophic blue (no constituent correlation)')
        else:
            labels.append('unassigned -- likely surplus component')
    return labels


def print_label_table(shapes, rho, present, labels, n_scenes=None):
    '''The band-ratio shape, the correlations and the resulting label, per archetype.'''
    width = 32 + 10 * len(present) + 40
    print('\n' + '=' * width)
    header = f'{len(shapes)} archetypes'
    if n_scenes is not None:
        header += f' over {n_scenes} scenes'
    print(header)
    print('=' * width)

    row = f'{"comp":>5}{"peak nm":>9}{"443/555":>9}{"670/555":>9}'
    for name in present:
        row += f'{_readable(name):>10}'
    print(row + '   label')
    print('-' * width)

    for k, shape in enumerate(shapes):
        row = (f'{k:>5}{shape["peak_nm"]:>9.0f}'
               f'{shape["Rrs443/555"]:>9.2f}{shape["Rrs670/555"]:>9.2f}')
        for j in range(len(present)):
            row += f'{rho[k, j]:>10.2f}'
        print(f'{row}   {labels[k]}')
    print('-' * width)

    if rho is None:
        print('no constituent granules matched -- labels fall back to shape only')
    else:
        print(f'rho is Spearman correlation of abundance against the constituent, '
              f'pooled over scenes, at {config.constituent_wavelength:.0f} nm')
