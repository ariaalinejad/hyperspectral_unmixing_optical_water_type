'''
Apply the ROI mask to granules that were ingested before download_pace.py
enforced it.

`extract_water_pixels` used to crop to the bounding *rectangle* of the in-ROI
pixels rather than masking on the ROI itself. A swath is a skewed parallelogram
in lon/lat, so that rectangle reached far outside the box -- the Baltic scenes
were cropped to 9-30E but stored pixels out to 33E, only 69-78% of each file
being genuinely inside.

Nothing was lost at ingest, only too much kept: the out-of-ROI pixels are on
disk with their latitude and longitude, so the correct mask can be applied
retroactively and the result is what a re-download through the fixed code would
produce. This script does that, in place.

Run with --apply to write; the default is a dry run that only reports.
'''

import argparse
import glob
import os
import shutil
import sys
import tempfile

import numpy as np
import xarray as xr

# this script lives in testing/, so the project root is not on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def roi_mask_for(ds, roi_box):
    '''Per-pixel bool, True inside the box, from the granule's own geolocation.'''
    lon_min, lon_max, lat_min, lat_max = roi_box
    lat = ds['latitude'].values
    lon = ds['longitude'].values
    return ((lon >= lon_min) & (lon <= lon_max)
            & (lat >= lat_min) & (lat <= lat_max))


def tighten(ds, keep):
    '''
    Crop to the bounding rectangle of `keep`.

    Only shrinks the array; the mask is what enforces the ROI, so a pixel left
    inside this rectangle but outside the box is already NaN by now.
    '''
    rows, cols = np.where(keep)
    if not len(rows):
        return None
    dims = ds['latitude'].dims
    return ds.isel({dims[0]: slice(rows.min(), rows.max() + 1),
                    dims[1]: slice(cols.min(), cols.max() + 1)})


def backfill(path, roi_box, apply=False, complevel=4):
    '''Mask one granule to the ROI. Returns (before, after) in-ROI pixel counts.'''
    with xr.open_dataset(path) as ds:
        ds.load()

    inside = roi_mask_for(ds, roi_box)
    before = ds['latitude'].size

    # NaN everything outside the box, exactly as the water mask does at ingest.
    # l2_flags is integer and carries no fill value, so it is left alone -- the
    # geolocation is what says which pixels are real, and the trailing crop
    # keeps the array honest.
    mask_da = xr.DataArray(inside, dims=ds['latitude'].dims)
    out = ds.copy()
    for name, values in ds.data_vars.items():
        if name == 'l2_flags':
            continue
        out[name] = values.where(mask_da)

    out = tighten(out, inside)
    if out is None:
        print(f'  {os.path.basename(path)}: no pixels inside ROI, skipped')
        return before, 0

    after = int(roi_mask_for(out, roi_box).sum())

    if apply:
        # write beside the target then move: an interrupted run must not leave a
        # half-written granule where a good one was
        out.attrs['roi_box'] = ' '.join(str(v) for v in roi_box)
        encoding = {n: {'zlib': True, 'complevel': complevel} for n in out.data_vars}
        directory = os.path.dirname(path)
        handle, tmp = tempfile.mkstemp(suffix='.nc', dir=directory)
        os.close(handle)
        try:
            out.to_netcdf(tmp, encoding=encoding)
            shutil.move(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    out.close()
    return before, after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true',
                        help='write the masked granules (default: dry run)')
    args = parser.parse_args()

    roi_box = config.roi_box
    if roi_box is None:
        raise SystemExit('config.roi_box is None -- nothing to mask to')

    print(f'target {config.target!r}, roi_box {roi_box}')
    print('APPLYING' if args.apply else 'DRY RUN -- no files written')
    print()
    print(f'{"granule":<46}{"stored":>10}{"in ROI":>10}{"kept":>8}')

    total_before = total_after = 0
    for product in ('AOP', 'IOP', 'BGC'):
        directory = config.product_path(product)
        if not os.path.isdir(directory):
            continue
        for path in sorted(glob.glob(os.path.join(directory, '*_water.nc'))):
            before, after = backfill(path, roi_box, apply=args.apply)
            total_before += before
            total_after += after
            name = f'{product}/{os.path.basename(path)[9:24]}'
            share = 100 * after / before if before else 0.0
            print(f'{name:<46}{before:>10,}{after:>10,}{share:>7.1f}%')

    print()
    share = 100 * total_after / total_before if total_before else 0.0
    print(f'{"ALL":<46}{total_before:>10,}{total_after:>10,}{share:>7.1f}%')
    if not args.apply:
        print('\nre-run with --apply to write these changes')


if __name__ == '__main__':
    main()
