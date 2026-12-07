'''
Shared configuration for the OWT unmixing pipeline.

Every module reads its paths, flag lists and band settings from here, so
download, fitting and interpretation cannot drift apart. Only things that are
genuinely local to one script (figure sizes, plot sample counts) stay there.
'''

import os

# %% target

target = 'baltic_sea'   # 'belgium', 'mediterranean', 'baltic_sea' or 'north_sea'

base_path = '/home/ariaa/smallSatLab/data/PACE'

# Per target: the dataset directory, the point a granule must contain, the ROI
# box granules are ranked on and cropped to, and the dates to pull.
# roi_box is (lon_min, lon_max, lat_min, lat_max); None ranks on cloud alone.

targets = {
    'belgium': {
        'dirname': 'belguim_owt_dataset',
        'latitude': 51.4586389,
        'longitude': 2.6763889,
        'roi_box': None,
        'dates': [f'2025-{m:02d}-01' for m in range(1, 13)],
    },
    'mediterranean': {
        'dirname': 'mediterranean_owt_dataset',
        'latitude': 38.0382222,
        'longitude': 12.4236389,
        'roi_box': (-6.0, 36.5, 30.0, 46.0),
        'dates': [f'2025-{m:02d}-01' for m in range(1, 13)],
    },
    'baltic_sea': {
        'dirname': 'baltic_sea_owt_dataset',
        'latitude': 55.0,
        'longitude': 13.0,
        'roi_box': (4.0, 30.0, 53.0, 61.0),
        # 'roi_box': (9.0, 30.0, 53.0, 66.0),
        'dates': [f'2025-{m:02d}-01' for m in range(2, 12)],
    },
    'north_sea': { # Pusedo Chattonella bloom
        'dirname': 'north_sea_chattonella_bloom',
        'latitude': 55.0,
        'longitude': 3.0,
        'roi_box': (-4.5, 16.0, 50.5, 61.0),
        'dates': ['2025-04-01T10:48']
    }
}

if target not in targets:
    raise ValueError(f'unknown target {target!r}; choose from {list(targets)}')

_t = targets[target]
target_latitude = _t['latitude']
target_longitude = _t['longitude']
roi_box = _t['roi_box']
date_list = _t['dates']

dataset_path = os.path.join(base_path, _t['dirname'])


def product_path(product):
    '''Directory holding one L2 suite for the active target.'''
    return os.path.join(dataset_path, product)


# %% products

# The L2 suites, as short_name / version / variables to keep.
#
# SFREFL is land-oriented: it skips the ocean-colour atmospheric correction, so
# over dark water `rhos` is dominated by residual aerosol path reflectance. Use
# AOP for anything water-leaving -- its `Rrs` is the properly corrected quantity.
products = {
    'SFREFL': ('PACE_OCI_L2_SFREFL', '3.1', ['rhos']),
    'AOP':    ('PACE_OCI_L2_AOP',    '3.2', ['Rrs', 'avw']),
    # a, bb, aph and Kd are hyperspectral (17 bands); CDOM+detritus and particle
    # backscatter are a value at 442nm plus a spectral slope
    'IOP':    ('PACE_OCI_L2_IOP',    '3.2', ['a', 'bb', 'aph', 'Kd',
                                             'adg_442', 'adg_s',
                                             'bbp_442', 'bbp_s']),
    'BGC':    ('PACE_OCI_L2_BGC',    '3.2', ['chlor_a', 'carbon_phyto', 'poc']),
}

# Suites pulled per granule. The first drives granule selection; the rest are
# matched to it by timestamp, so all describe the same pixels.
#
# SFREFL is here for the quicklook RGB only -- nothing is fitted on it. Because
# it is matched to the same granule as AOP, each RGB shows exactly the scene its
# abundance maps were unmixed from.
download_products = ['AOP', 'IOP', 'BGC', 'SFREFL']


# %% constituents

# wavelength the IOP shares are evaluated at
constituent_wavelength = 442.0

# Columns the archetypes are correlated against, in figure order. Available:
#   shares      'aph/a (phyto share)'  'adg/a (CDOM share)'  'bbp/bb (TSS share)'
#               'aw/a (clear share)'   'u = bb/(a+bb)'
#   magnitudes  'aph (phyto)'  'adg_442 (CDOM)'  'bbp_442 (TSS)'
#               'bbp_s'  'Kd'  'chl-a'  'poc'
# A share says what a pixel is made of, a magnitude how much of it there is; the
# two disagree here, so keep at least one of each.
# Names not listed are computed but left out of the figures.
# See working-notes/design_notes.md, "Shares and magnitudes measure different
# things" before removing any of these.
constituent_columns = [
    'chl-a',
    'aph (phyto)',
    'aph/a (phyto share)',
    'adg/a (CDOM share)',
    'bbp/bb (TSS share)',
    # 'aw/a (clear share)',
    'Kd',
]

# the suite the archetypes are fitted on, and its spectra variable
product = 'AOP'
spectra_var = 'Rrs'

aop_path = product_path('AOP')
iop_path = product_path('IOP')
bgc_path = product_path('BGC')


# %% quality flags

# Rejected *at ingest*: only the flags meaning no usable retrieval exists at all,
# so nothing recoverable is thrown away by the download step. Quality flags stay
# out of this list -- masking them here would destroy the reflectance and make
# the training/inference distinction impossible without re-downloading.
#
# Water-type flags are in neither list: TURBIDW, COCCOLITH, CHLWARN and COASTZ
# mark real ocean water types, which are exactly what we want to unmix.
save_reject_flags = [
    'ATMFAIL',      # atmospheric correction failed -- no Rrs produced
    'LAND',         # land pixel
    'CLDICE',       # cloud or ice
    'BOWTIEDEL',    # bowtie-deleted pixel, no data
    'PRODFAIL',     # product generation failure
]

# Per-product override of save_reject_flags, for suites where the default list
# is the wrong question. SFREFL exists to produce a true-colour backdrop, and
# land and cloud are the context that makes one readable -- masking them leaves
# a Baltic scene 75% black. SFREFL is a land-oriented product anyway, so its
# rhos over land is a valid retrieval rather than something to throw away.
# Only the flags meaning no retrieval exists at all are kept here.
product_reject_flags = {
    'SFREFL': ['ATMFAIL', 'BOWTIEDEL', 'PRODFAIL'],
}


def reject_flags_for(product):
    '''Ingest reject list for one suite, falling back to save_reject_flags.'''
    return product_reject_flags.get(product, save_reject_flags)


# Excluded from *training* only -- these pixels have a retrieval, but a degraded
# one. Archetypes are extreme points of the data cloud, so a contaminated
# spectrum would be picked as a vertex and corrupt the whole set. They are still
# unmixed at inference, which is what keeps the coastal water on the maps.
training_reject_flags = [
    'HIGLINT',      # high sun glint
    'HILT',         # very high or saturated radiance
    'HISATZEN',     # high satellite zenith angle
    'HISOLZEN',     # high solar zenith angle
    'STRAYLIGHT',   # stray light contamination (cloud/land adjacency)
    'SEAICE',       # sea ice
    'MAXAERITER',   # aerosol iteration limit hit -- marginal correction
    'ATMWARN',      # atmospheric correction warning
    'FILTER',       # pixel removed by the L2 filter
]


# %% spectra

# Outside 400-700nm the retrievals are mostly noise -- 40% of AOP spectra go
# negative at 346nm and 45% at 719nm, against <1% at 442nm.
band_range = (400.0, 700.0)

# Reject spectra brighter than this at 1618/2131 nm, catching thin cloud the
# CLDICE flag misses. Must be None for AOP Rrs, which has no SWIR bands.
swir_thresh = None

# scenes with fewer usable water spectra than this are skipped
min_usable_spectra = 1000

# Binning the spectra before fitting. Total number of bands is 172, so binning by 4 gives 43 bands
binning_factor = 4


# %% model

n_components = 5            # number of archetypes to extract
n_scenes = 10                # number of scenes to fit on
num_pixels_per_scene = 5000  # training spectra kept per scene
selection_seed = 42
random_seed = 42

# solver settings, shared so a loaded fit is applied by the same solver that made it
edaa_kwargs = dict(M=10, T=30, K1=10, K2=10, AA_init=True)
# edaa_kwargs = dict(M=200, T=50, K1=30, K2=30, AA_init=True)
# values used in Joe's paper: p=4 endmembers, with M = 200 runs,T = 50 outer iterations for each run, and K1 = K2 = 30 in-ner iterations

_here = os.path.dirname(os.path.abspath(__file__))
endmember_path = os.path.join(_here, 'endmembers.npz')
figure_dir = '/home/ariaa/smallSatLab/output_figures/unmixing_for_owt/'


# %% presentation

# Short display names for the archetypes, in fit order. Used for figure titles,
# legends and tick labels; None falls back to AA_1 ... AA_p. These are editorial
# readings of the correlation table rather than something the fit produces, so
# they live here -- change them once and every figure follows.
archetype_names = [
    'AA-1',
    'AA-2',
    'AA-3',
    'AA-4',
    'AA-5',
]

# Where a panel is too narrow for the full name -- the 3-wide abundance map
# grid, radar axes -- these are used instead.
archetype_short_names = [
    'AA-1',
    'AA-2',
    'AA-3',
    'AA-4',
    'AA-5',
]

# Figures are authored at their final printed size, so a font set to 14 here
# prints as a true 14 pt on the poster and dpi is the only scaling left. One A0
# poster column is 245 mm wide.
column_width_in = 245 / 25.4
figure_dpi = 300
