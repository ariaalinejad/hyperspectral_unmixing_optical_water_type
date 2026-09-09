'''
Pull the SFREFL suite for granules already downloaded for the active target.

SFREFL is the quicklook RGB source. It was not in `download_products` when the
science suites were fetched, so it is missing for targets ingested earlier; this
adds it without re-fetching AOP/IOP/BGC. Granules are matched by timestamp to
the AOP files on disk, so each RGB shows exactly the scene its abundance maps
were unmixed from.

Ingested through the same `extract_water_pixels`/`save_masked_reflectance` path
as everything else, so the ROI clip is applied identically -- but with
config.reject_flags_for('SFREFL'), which keeps land and cloud so the composite
is a readable scene rather than a ribbon of water on black.
'''

import glob
import os
import sys

import earthaccess

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
import download_pace as dp


def month_span(stem):
    '''(start, end) covering the month of a granule stem, for the CMR search.'''
    import calendar
    date = stem.split('.')[1]
    year, month = int(date[:4]), int(date[4:6])
    last = calendar.monthrange(year, month)[1]
    return (f'{year}-{month:02d}-01T00:00:00Z',
            f'{year}-{month:02d}-{last}T23:59:59Z')


def main():
    short_name, version, _ = config.products['SFREFL']
    out_dir = config.product_path('SFREFL')
    os.makedirs(out_dir, exist_ok=True)

    stems = [os.path.basename(p).split('.L2.')[0]
             for p in sorted(glob.glob(os.path.join(config.aop_path, '*_water.nc')))]
    print(f'{len(stems)} AOP granules on disk for target {config.target!r}')

    earthaccess.login(persist=True)
    bbox = (config.target_longitude - 1, config.target_latitude - 1,
            config.target_longitude + 1, config.target_latitude + 1)

    for stem in stems:
        target = os.path.join(out_dir, f'{stem}.L2.SFREFL.V3_1_water.nc')
        if os.path.exists(target):
            print(f'  {stem}: already have it, skipping')
            continue

        granule = dp.sibling_granule(short_name, version, stem,
                                     month_span(stem), bbox)
        if granule is None:
            print(f'  {stem}: no SFREFL sibling, skipping')
            continue

        raw = earthaccess.download(granule, local_path=out_dir)
        water_mask, l2_flags, roi_slice = dp.extract_water_pixels(
            raw, reject_flags=config.reject_flags_for('SFREFL'),
            roi_box=config.roi_box, verbose=False)
        saved = dp.save_masked_reflectance(
            raw, water_mask, 'SFREFL', l2_flags=l2_flags, roi_slice=roi_slice,
            output_dir=out_dir,
            reject_flags=config.reject_flags_for('SFREFL'))
        print(f'  {stem}: kept {water_mask.sum():,} px -> {os.path.basename(saved)}')

        # drop the full-size granule now the compressed copy exists
        original = raw[0] if isinstance(raw, (list, tuple)) else raw
        if os.path.exists(original):
            os.remove(original)


if __name__ == '__main__':
    main()
