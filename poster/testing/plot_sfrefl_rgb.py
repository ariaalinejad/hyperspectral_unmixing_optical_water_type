'''Render a projected true-colour RGB for every SFREFL granule of the target.'''

import glob
import os
import sys

import matplotlib
matplotlib.use('Agg')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
import download_pace as dp

paths = sorted(glob.glob(os.path.join(config.product_path('SFREFL'), '*_water.nc')))
print(f'{len(paths)} SFREFL granules for target {config.target!r}')
for path in paths:
    dp.plot_rgb_composite(path, config.figure_dir)
