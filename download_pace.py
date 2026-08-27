# %% imports
import calendar
import earthaccess
import numpy as np
import os
import netCDF4 as nc
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.path import Path


# %% definitions and configurations

target = 'baltic_sea' # 'belgium' or 'mediterranean'

download_path = '/home/ariaa/smallSatLab/data/PACE' # path to download pace data to

pace_data_format = 'l2' # 'l1b' or 'l2' data to download

# Which L2 product to pull, as short_name / version / variables to keep.
#
# SFREFL is a land-oriented surface reflectance product: it does not run the
# ocean-colour atmospheric correction, so over dark water `rhos` is dominated by
# residual aerosol path reflectance (median 0.016 at 865nm and 0.008 at 1618nm,
# where real water is ~0). Use AOP for anything water-leaving -- `Rrs` there is
# the properly corrected, vicariously calibrated quantity.
#
# AOP and IOP granules are published at the same timestamps as SFREFL, so the
# granule picker below returns matched scenes across all three.
products = {
    'SFREFL': ('PACE_OCI_L2_SFREFL', '3.1', ['rhos']),
    'AOP':    ('PACE_OCI_L2_AOP',    '3.2', ['Rrs', 'avw']),
    # aph is hyperspectral (17 bands); CDOM+detritus and particle backscatter are
    # published as a value at 442nm plus a spectral slope, not as full spectra
    'IOP':    ('PACE_OCI_L2_IOP',    '3.2', ['aph', 'adg_442', 'adg_s',
                                             'bbp_442', 'bbp_s']),
    # chlorophyll concentration proper, rather than the aph absorption proxy
    'BGC':    ('PACE_OCI_L2_BGC',    '3.2', ['chlor_a', 'carbon_phyto', 'poc']),
}
product = 'AOP'

short_name, version, keep_variables = products[product]

# Bands nearest these are kept even for masked-out pixels, so land and cloud can
# be rendered as a true-colour backdrop beneath the abundance maps rather than
# appearing as blank holes. Roughly the sRGB primaries.
rgb_targets = (645.0, 555.0, 470.0)  # red, green, blue in nm

# l2_flags to reject when building the "usable water" mask.
# These are all quality / cloud / glint / geometry problems.
#
# NB: water-type flags are deliberately NOT in this list. TURBIDW, COCCOLITH,
# CHLWARN and COASTZ mark real, physically interesting ocean water types --
# they are exactly what we want to unmix, so rejecting them would throw away
# the signal we are looking for.
reject_flags = [
    'ATMFAIL',      # atmospheric correction failed
    'LAND',         # land pixel
    'CLDICE',       # cloud or ice
    'HIGLINT',      # high sun glint
    'HILT',         # very high or saturated radiance
    'HISATZEN',     # high satellite zenith angle
    'HISOLZEN',     # high solar zenith angle
    'STRAYLIGHT',   # stray light contamination (cloud/land adjacency)
    'SEAICE',       # sea ice
    'NAVFAIL',      # navigation failure
    'MAXAERITER',   # aerosol iteration limit hit -- marginal correction
    'ATMWARN',      # atmospheric correction warning
    'BOWTIEDEL',    # bowtie-deleted pixel
    'PRODFAIL',     # product generation failure
    'FILTER',       # pixel removed by the L2 filter
]

# set True to re-process granules whose *_water.nc output already exists.
# needed whenever reject_flags changes, since the saved output depends on it.
# NB: set this back to False once the re-download is done, otherwise every run
# re-pulls ~750 MB per granule.
overwrite_existing = True


# a granule must cover at least this fraction of the best coverage available that
# month before its cloud cover is considered. 1.0 always takes the widest swath
# and ignores cloud; 0.0 ignores coverage and picks purely on cloud.
min_coverage_frac = 0.8


if target == 'belgium':
    target_latitude = 51.4586389
    target_longitude= 2.6763889

    roi_box = None  # no region of interest, rank on cloud alone

    date_list = [
                '2025-01-01',
                '2025-02-01',
                '2025-03-01',
                '2025-04-01',
                '2025-05-01',
                '2025-06-01',
                '2025-07-01',
                '2025-08-01',
                '2025-09-01',
                '2025-10-01',
                '2025-11-01',
                '2025-12-01',
                ] # one from each month of 2025
    download_path = os.path.join(download_path, 'belguim_owt_dataset') # path to download pace data to
elif target == 'mediterranean':
    target_latitude = 38.0382222
    target_longitude= 12.4236389

    # (lon_min, lon_max, lat_min, lat_max) enclosing the whole basin. Granules are
    # ranked by how much of this they cover, so that a swath merely clipping the
    # target with one corner loses to one that spans the sea.
    roi_box = (-6.0, 36.5, 30.0, 46.0)

    date_list = [
                '2025-01-01',
                '2025-02-01',
                '2025-03-01',
                '2025-04-01',
                '2025-05-01',
                '2025-06-01',
                '2025-07-01',
                '2025-08-01',
                '2025-09-01',
                '2025-10-01',
                '2025-11-01',
                '2025-12-01',
                ] # one from each month of 2025
    download_path = os.path.join(download_path, 'mediterranean_owt_dataset')
elif target == 'baltic_sea':
    target_latitude = 55.0
    target_longitude= 13.0

    roi_box = (9.0, 30.0, 53.0, 66.0) # (lon_min, lon_max, lat_min, lat_max) enclosing the whole basin

    date_list = [
                '2025-01-01',
                '2025-02-01',
                '2025-03-01',
                '2025-04-01',
                '2025-05-01',
                '2025-06-01',
                '2025-07-01',
                '2025-08-01',
                '2025-09-01',
                '2025-10-01',
                '2025-11-01',
                '2025-12-01',
                '2026-08-25', # single capture of 2026 algae bloom
                ] # one from each month of 2025
    download_path = os.path.join(download_path, 'baltic_sea_owt_dataset')
else:
    print(f'[ERROR] - Target {target} not recognized. Please choose a valid target.')

# keep each product in its own subdirectory so Rrs, IOP and rhos scenes for the
# same granule never mix
download_path = os.path.join(download_path, product)

# %% funcitons

def _granule_polygon(result):
    '''(N, 2) array of (longitude, latitude) for a granule's spatial footprint.'''
    points = (result['umm']['SpatialExtent']['HorizontalSpatialDomain']
              ['Geometry']['GPolygons'][0]['Boundary']['Points'])
    return np.array([[p['Longitude'], p['Latitude']] for p in points])


def _roi_grid(roi_box, spacing=0.25):
    '''Regular (N, 2) lon/lat grid over a (lon_min, lon_max, lat_min, lat_max) box.'''
    lon_min, lon_max, lat_min, lat_max = roi_box
    lons = np.arange(lon_min, lon_max + spacing, spacing)
    lats = np.arange(lat_min, lat_max + spacing, spacing)
    grid = np.meshgrid(lons, lats)
    return np.column_stack([grid[0].ravel(), grid[1].ravel()])


def select_best_granule(results, target_latitude, target_longitude, roi_box=None,
                        min_coverage_frac=0.8, verbose=True):
    '''
    Pick the granule that best covers the region of interest with the fewest clouds.

    CMR's UMM-G metadata carries a per-granule `CloudCover` percentage and the
    footprint polygon, so both criteria are free -- no download required. Over a
    whole-month search, choosing the clearest granule rather than a fixed calendar
    date cuts expected cloud cover by 20-35 percentage points.

    Cloud alone is not enough, though. Requiring only that the footprint contain
    the target point is satisfied by a swath that clips the target with one
    corner, which yields a scene that is almost entirely off-region. So when
    `roi_box` is given, granules are first ranked by how much of that box they
    cover, and only those within `min_coverage_frac` of the best available
    coverage compete on cloud.

    Coverage is measured by sampling a regular grid over the box and counting how
    many points fall inside the footprint. The box may include land -- that adds
    a roughly constant offset to every granule, so the *ranking* is unaffected.

    Granules with no CloudCover reported are ineligible (treating a missing value
    as 0 would make them win every time). If that leaves nothing, fall back to the
    most-centered granule so a month can never come back empty.

    Parameters
    ----------
    results : list
        earthaccess search results for one time window.
    target_latitude, target_longitude : float
        The point the granule must cover, and the fallback centering reference.
    roi_box : (lon_min, lon_max, lat_min, lat_max), optional
        Region the granule should span. None ranks on cloud alone, requiring only
        that the footprint contain the target point.
    min_coverage_frac : float
        Coverage threshold, as a fraction of the best coverage seen that month.
    verbose : bool
        Print what was chosen and how many granules were in contention.

    Returns
    -------
    int
        Index into `results` of the chosen granule.
    '''
    roi_points = None if roi_box is None else _roi_grid(roi_box)

    eligible, cloud, coverage = [], [], []
    for j, result in enumerate(results):
        cc = result['umm'].get('CloudCover')
        if cc is None:
            continue
        footprint = Path(_granule_polygon(result))
        if not footprint.contains_point((target_longitude, target_latitude)):
            continue
        eligible.append(j)
        cloud.append(float(cc))
        coverage.append(1.0 if roi_points is None
                        else footprint.contains_points(roi_points).mean())

    if eligible:
        cloud = np.array(cloud)
        coverage = np.array(coverage)
        wide_enough = coverage >= min_coverage_frac * coverage.max()

        # among the granules that span enough of the region, take the clearest
        pick = np.flatnonzero(wide_enough)[np.argmin(cloud[wide_enough])]
        if verbose:
            print(f'[INFO] - {len(eligible)}/{len(results)} granules contain the target, '
                  f'{wide_enough.sum()} cover >={min_coverage_frac:.0%} of the best '
                  f'coverage; chose {coverage[pick]:.1%} coverage at '
                  f'{cloud[pick]:.1f}% cloud')
        return eligible[pick]

    # nothing reported cloud cover, or nothing contained the target -- rank by
    # how centered the target is in the footprint instead
    # https://stackoverflow.com/questions/4609846/find-point-which-sum-of-distances-to-set-of-other-points-is-minimal
    print('[WARN] - no granule with cloud cover contains the target, '
          'falling back to the most centered granule')
    scores = np.array([
        np.hypot(*(_granule_polygon(r) - [target_longitude, target_latitude]).T).sum()
        for r in results
    ])
    return int(np.argmin(scores))


def extract_water_pixels(pace_full_file, reject_flags=reject_flags, verbose=True):
    '''
    Build a boolean "usable water" mask for a PACE OCI L2 file using the standard
    ocean-color `l2_flags` bitmask stored in the `geophysical_data` group
    (the same flag scheme used across NASA OBPG/SeaDAS L2 products).

    A pixel is kept if none of the bits named in `reject_flags` are set. Flag
    names are resolved against the file's own `flag_meanings` / `flag_masks`
    attributes, so any name not present in this product is skipped with a
    warning rather than silently mismatching a bit.

    Parameters
    ----------
    pace_full_file : str, Path, or list/tuple thereof
        Path to a downloaded PACE L2 netCDF file (or the list returned by
        earthaccess.download(), in which case the first entry is used).
    reject_flags : list of str
        Flag names to reject. Defaults to the module-level `reject_flags`.
    verbose : bool
        Print a per-flag breakdown of how many pixels each flag removes.

    Returns
    -------
    water_mask : numpy.ndarray of bool
        True where the pixel is usable water, same shape as l2_flags.
    l2_flags : numpy.ndarray of int32
        The raw flag field, returned so it can be stored alongside the
        reflectance and the mask can be recomputed later without re-downloading.
    '''


    if isinstance(pace_full_file, (list, tuple)):
        pace_full_file = pace_full_file[0]

    with nc.Dataset(pace_full_file) as ds:
        flags_var = ds.groups['geophysical_data'].variables['l2_flags']
        l2_flags = np.asarray(flags_var[:]).astype(np.int32)
        flag_meanings = flags_var.flag_meanings.split()
        flag_masks = np.asarray(flags_var.flag_masks)

    name_to_bit = dict(zip(flag_meanings, flag_masks))

    missing = [f for f in reject_flags if f not in name_to_bit]
    if missing:
        print(f'[WARN] - flags not present in this product, ignored: {missing}')
        print(f'[WARN] - available flags: {flag_meanings}')

    reject_bits = 0
    for flag in reject_flags:
        if flag in name_to_bit:
            reject_bits |= int(name_to_bit[flag])

    water_mask = (l2_flags & reject_bits) == 0

    if verbose:
        total = l2_flags.size
        print(f'[INFO] - flag breakdown (fraction of scene set, before combining):')
        for flag in reject_flags:
            if flag in name_to_bit:
                frac = ((l2_flags & int(name_to_bit[flag])) != 0).mean()
                print(f'           {flag:<12s} {100 * frac:6.2f}%')
        print(f'[INFO] - kept {water_mask.sum()} / {total} pixels '
              f'({100 * water_mask.mean():.2f}%) as usable water')

    return water_mask, l2_flags


def save_masked_reflectance(pace_full_file, water_mask, l2_flags=None, output_dir=None,
                            keep_variables=keep_variables, complevel=4):
    '''
    Extract the geophysical variables of interest from a PACE OCI L2 file, apply
    the water mask (rejected pixels set to NaN), and write the result to a
    compressed netCDF file via xarray.

    Works for any of the OBPG L2 suites -- SFREFL (`rhos`), AOP (`Rrs`) or IOP
    (`aph`, `adg`, `bbp`) -- since they share the group layout and flag scheme.

    The raw `l2_flags` field is stored alongside the data so the mask can be
    recomputed with a different set of reject_flags later, without having to
    re-download the source granule.

    Parameters
    ----------
    pace_full_file : str, Path, or list/tuple thereof
        Path to the downloaded PACE L2 netCDF file (or the list returned by
        earthaccess.download(), in which case the first entry is used).
    water_mask : numpy.ndarray of bool
        Mask from extract_water_pixels(), True where the pixel is usable water.
    l2_flags : numpy.ndarray, optional
        Raw flag field from extract_water_pixels(), saved into the output.
    output_dir : str, optional
        Directory to write the compressed file to. Defaults to the same
        directory as pace_full_file.
    keep_variables : list of str
        Names in the `geophysical_data` group to mask and save. Any name absent
        from the product is skipped with a warning.
    complevel : int
        zlib compression level passed to xarray's to_netcdf encoding.

    Returns
    -------
    str
        Path to the saved compressed, water-masked netCDF file.
    '''
    if isinstance(pace_full_file, (list, tuple)):
        pace_full_file = pace_full_file[0]

    with xr.open_dataset(pace_full_file, group='geophysical_data') as geo_ds, \
         xr.open_dataset(pace_full_file, group='navigation_data') as nav_ds, \
         xr.open_dataset(pace_full_file, group='sensor_band_parameters') as band_ds:

        missing = [v for v in keep_variables if v not in geo_ds]
        if missing:
            print(f'[WARN] - variables not in this product, ignored: {missing}')
            print(f'[WARN] - available: {list(geo_ds.data_vars)}')

        present = [v for v in keep_variables if v in geo_ds]
        if not present:
            raise KeyError(f'none of {keep_variables} found in {pace_full_file}')

        data_vars = {name: geo_ds[name] for name in present}

        # Products disagree on what the band dimension is called -- SFREFL `rhos`
        # uses `wavelength_3d`, AOP `Rrs` uses `wavelength`. Standardise on
        # `wavelength_3d` so downstream code is product-agnostic.
        band_dims = {v.dims[-1] for v in data_vars.values() if v.ndim == 3}

        # keep the raw flags so the mask can be redefined later without re-downloading
        if l2_flags is not None:
            flags_da = xr.DataArray(l2_flags, dims=geo_ds[present[0]].dims[:2])
            # carry flag_meanings / flag_masks so the saved field is self-describing
            flags_da.attrs.update(geo_ds['l2_flags'].attrs)
            data_vars['l2_flags'] = flags_da

        out_ds = xr.Dataset(
            data_vars,
            coords={
                'latitude': (nav_ds['latitude'].dims, nav_ds['latitude'].values),
                'longitude': (nav_ds['longitude'].dims, nav_ds['longitude'].values),
            },
        )
        out_ds.attrs['reject_flags'] = ' '.join(reject_flags)
        out_ds.attrs['product'] = product

        for dim in band_dims:
            n = out_ds.sizes[dim]
            # sensor_band_parameters carries several band tables of different
            # lengths (AOP has a 286-band `wavelength` alongside the 172-band
            # `wavelength_3d` that Rrs actually uses), so match on length rather
            # than on name
            values = None
            if dim in geo_ds.coords and geo_ds[dim].size == n:
                values = geo_ds[dim].values
            else:
                for cand in ('wavelength_3d', 'wavelength'):
                    if cand in band_ds and band_ds[cand].size == n:
                        values = band_ds[cand].values
                        break
            if values is None:
                print(f'[WARN] - no band table of length {n} found for dim {dim!r}')
                continue
            out_ds = out_ds.assign_coords({dim: values})
            if dim != 'wavelength_3d':
                out_ds = out_ds.rename({dim: 'wavelength_3d'})

        # Apply the water mask, but keep the three RGB bands everywhere. Rejected
        # pixels (land, cloud, glint) then still carry enough to render a
        # true-colour backdrop under the abundance maps, instead of being a blank
        # white hole. The spectral bands are still NaN there, so
        # filter_valid_spectra -- which requires *every* band in range to be
        # finite -- keeps excluding them from the fit.
        mask_da = xr.DataArray(water_mask, dims=geo_ds[present[0]].dims[:2])
        rgb_wavelengths = []
        if 'wavelength_3d' in out_ds.coords:
            wl = out_ds['wavelength_3d'].values
            rgb_idx = [int(np.argmin(np.abs(wl - t))) for t in rgb_targets]
            rgb_wavelengths = [float(wl[i]) for i in rgb_idx]
            band_keep = np.zeros(len(wl), dtype=bool)
            band_keep[rgb_idx] = True
            band_keep_da = xr.DataArray(band_keep, dims=['wavelength_3d'])

        for name in present:
            var = out_ds[name]
            if 'wavelength_3d' in var.dims and rgb_wavelengths:
                out_ds[name] = var.where(mask_da | band_keep_da)
            else:
                out_ds[name] = var.where(mask_da)

        if rgb_wavelengths:
            # record which bands survive masking, so the plotting code does not
            # have to rediscover them
            out_ds.attrs['rgb_wavelengths'] = rgb_wavelengths

        if output_dir is None:
            output_dir = os.path.dirname(pace_full_file)
        base = os.path.splitext(os.path.basename(pace_full_file))[0]
        output_path = os.path.join(output_dir, f'{base}_water.nc')

        encoding = {name: {'zlib': True, 'complevel': complevel} for name in out_ds.data_vars}
        out_ds.to_netcdf(output_path, encoding=encoding)

    return output_path


# %% main

def main():

    print(f'[INFO] - Captures to download  {len(date_list)}')


    # search the whole month each date falls in, rather than that single day, so
    # that select_best_granule() has something to choose between (typically
    # 40-50 granules instead of 1-2)
    datetime_range_list = []
    for date in date_list:
        year, month = int(date[:4]), int(date[5:7])
        last_day = calendar.monthrange(year, month)[1]
        datetime_range_list.append((f'{year}-{month:02d}-01T00:00:01Z',
                                    f'{year}-{month:02d}-{last_day}T23:59:59Z'))

    # login to earthaccess
    auth = earthaccess.login(persist=True)

    # get cut out data for each datetime range
    for i in range(len(datetime_range_list)):
        tspan = (datetime_range_list[i][0], datetime_range_list[i][1])
        bbox = (target_longitude-1, target_latitude-1, target_longitude+1, target_latitude+1)

        results = earthaccess.search_data(
            short_name=short_name,
            version=version,
            temporal=tspan,
            bounding_box=bbox,
        )
        print(f'[INFO] - {date_list[i][:7]}: {len(results)} granules found')

        if not len(results):
            print(f'[WARN] - no granules for {date_list[i][:7]}, skipping.')
            continue

        best_capture_idx = select_best_granule(results, target_latitude, target_longitude,
                                               roi_box=roi_box,
                                               min_coverage_frac=min_coverage_frac)

        # download data if file does not already exist
        filename = os.path.basename(results[best_capture_idx].data_links()[0])[:-3]+"_water.nc"
        local_filepath = os.path.join(download_path, filename)

        if os.path.exists(local_filepath) and not overwrite_existing:
            print(f'[INFO] - {filename} already exists, skipping download.')
            continue
        else:
            full_pace_file = earthaccess.download(results[best_capture_idx], local_path=download_path) # take the capture where the target lat-lon is most centered

        # extract usable water pixels (rejects cloud, glint, bad geometry, ...)
        water_mask, l2_flags = extract_water_pixels(full_pace_file)
        plt.figure()
        plt.title(f'Water Mask for {filename}')
        plt.imshow(water_mask)
        plt.colorbar()
        plt.show()

        # extract the surface reflectance data, apply the water mask, and save it compressed
        output_path = save_masked_reflectance(full_pace_file, water_mask, l2_flags=l2_flags, output_dir=download_path)
        print(f'[INFO] - Saved water-masked reflectance to {output_path}')

        # delete the original full-size netcdf now that the compressed water-only copy is saved
        original_file = full_pace_file[0] if isinstance(full_pace_file, (list, tuple)) else full_pace_file
        os.remove(original_file)
        print(f'[INFO] - Deleted original file {original_file}')


# Allow running in both script and interactive environments
try:
    __IPYTHON__
    main()
except NameError:
    if __name__ == "__main__":
        main()