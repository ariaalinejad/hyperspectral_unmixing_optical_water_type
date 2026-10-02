# %% imports
import calendar
import earthaccess
import numpy as np
import os
import netCDF4 as nc
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.path import Path

import config

# %% definitions and configurations

# target, ROI, dates, products and flag lists all live in config.py
target = config.target
products = config.products
download_products = config.download_products

# The suite the quicklook RGB is rendered from. SFREFL keeps land and cloud, so
# it gives a readable scene; AOP is the fallback when SFREFL was not pulled.
rgb_product = 'SFREFL' if 'SFREFL' in download_products else 'AOP'
save_reject_flags = config.save_reject_flags
target_latitude = config.target_latitude
target_longitude = config.target_longitude
roi_box = config.roi_box
date_list = config.date_list
download_path = config.dataset_path
figure_dir = config.figure_dir

# set True to re-process granules whose *_water.nc output already exists. Needed
# whenever save_reject_flags changes, since the saved output depends on it.
# NB: set back to False once done, otherwise every run re-pulls ~750 MB/granule.
overwrite_existing = True

exact_date = True # if True, only download granules that exactly match the requested date

# %% functions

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
                        verbose=True):
    '''
    For each day, pick the granule with best ROI coverage. Then pick the day
    with the lowest cloud cover among those daily winners.

    For each calendar day in the search results, selects the granule that covers
    the most of the region of interest (or contains the target point if roi_box
    is None). Then, returns the granule from the day with the lowest cloud cover.

    Parameters
    ----------
    results : list
        earthaccess search results for one time window.
    target_latitude, target_longitude : float
        The point the granule must cover, and the reference for calculating coverage.
    roi_box : (lon_min, lon_max, lat_min, lat_max), optional
        Region to measure coverage over. None means coverage is 1.0 for any
        granule containing the target point.
    verbose : bool
        Print what was chosen.

    Returns
    -------
    int
        Index into `results` of the chosen granule.
    '''
    roi_points = None if roi_box is None else _roi_grid(roi_box)

    # Group granules by day
    by_day = {}
    for j, result in enumerate(results):
        cc = result['umm'].get('CloudCover')
        if cc is None:
            continue

        footprint = Path(_granule_polygon(result))
        if not footprint.contains_point((target_longitude, target_latitude)):
            continue

        # Extract date (YYYY-MM-DD)
        date_str = result['umm']['TemporalExtent']['RangeDateTime']['BeginningDateTime'][:10]

        coverage = 1.0 if roi_points is None else footprint.contains_points(roi_points).mean()

        if date_str not in by_day:
            by_day[date_str] = []
        by_day[date_str].append((j, float(cc), coverage))

    if not by_day:
        # Fallback: pick the most centered granule
        print('[WARN] - no granule with cloud cover contains the target, '
              'falling back to the most centered granule')
        scores = np.array([
            np.hypot(*(_granule_polygon(r) - [target_longitude, target_latitude]).T).sum()
            for r in results
        ])
        return int(np.argmin(scores))

    # For each day, pick the granule with best coverage (tiebreak by lowest cloud)
    daily_best = {}
    for day, granules in by_day.items():
        best_idx, best_cloud, best_coverage = max(granules, key=lambda x: (x[2], -x[1]))
        daily_best[day] = (best_idx, best_cloud, best_coverage)

    # Pick the day with lowest cloud cover
    day_with_min_cloud = min(daily_best.items(), key=lambda x: x[1][1])
    pick_idx, pick_cloud, pick_coverage = day_with_min_cloud[1]

    if verbose:
        print(f'[INFO] - chose day {day_with_min_cloud[0]} with {pick_coverage:.1%} coverage at {pick_cloud:.1f}% cloud')

    return pick_idx


def sibling_granule(short_name, version, stem, tspan, bbox):
    '''
    The granule of another product suite covering the same acquisition.

    AOP, IOP and BGC are published from the same L2 scene, so the file names
    share a `PACE_OCI.<timestamp>` stem. Matching on that stem is what guarantees
    the three products describe identical pixels -- a search by time and place
    alone would happily return a neighbouring granule.

    Returns None if the suite has no granule for this acquisition.
    '''
    for result in earthaccess.search_data(short_name=short_name, version=version,
                                          temporal=tspan, bounding_box=bbox):
        if os.path.basename(result.data_links()[0]).startswith(stem):
            return result
    return None


def extract_water_pixels(pace_full_file, reject_flags=save_reject_flags, roi_box=None, verbose=True):
    '''
    Build a boolean "usable water" mask for a PACE OCI L2 file using the standard
    ocean-color `l2_flags` bitmask stored in the `geophysical_data` group.

    A pixel is kept if none of the bits named in `reject_flags` are set, and, if
    `roi_box` is given, only if it also falls inside that box.

    The ROI is enforced two ways, and it needs both. `roi_slice` is the smallest
    rectangle of rows and columns holding the in-ROI pixels, which is what keeps
    the saved arrays small. But a swath is a skewed parallelogram in lon/lat, so
    that rectangle is much wider than the box -- cropping a Baltic granule to a
    9-30E ROI this way left pixels out to 33E. So the per-pixel ROI test is also
    folded into `water_mask`, which is what actually guarantees that nothing
    outside the box survives.

    Flag names are resolved against the file's own `flag_meanings` / `flag_masks`
    attributes, so any name not present in this product is skipped with a warning.

    Parameters
    ----------
    pace_full_file : str, Path, or list/tuple thereof
        Path to a downloaded PACE L2 netCDF file (or the list returned by
        earthaccess.download(), in which case the first entry is used).
    reject_flags : list of str
        Flag names to reject. Defaults to the module-level `save_reject_flags`.
    roi_box : (lon_min, lon_max, lat_min, lat_max), optional
        If given, only keep pixels within this bounding box.
    verbose : bool
        Print a per-flag breakdown of how many pixels each flag removes.

    Returns
    -------
    water_mask : numpy.ndarray of bool
        True where the pixel is usable water.
    l2_flags : numpy.ndarray of int32
        The raw flag field.
    roi_slice : tuple of slices, or None
        Row and column slices bounding the ROI region of the full granule. Both
        `water_mask` and `l2_flags` are already cropped to it.
    '''

    if isinstance(pace_full_file, (list, tuple)):
        pace_full_file = pace_full_file[0]

    with nc.Dataset(pace_full_file) as ds:
        flags_var = ds.groups['geophysical_data'].variables['l2_flags']
        l2_flags = np.asarray(flags_var[:]).astype(np.int32)
        flag_meanings = flags_var.flag_meanings.split()
        flag_masks = np.asarray(flags_var.flag_masks)

        roi_slice = None
        roi_mask = None
        if roi_box is not None:
            latitude = np.asarray(ds.groups['navigation_data'].variables['latitude'][:])
            longitude = np.asarray(ds.groups['navigation_data'].variables['longitude'][:])

            lon_min, lon_max, lat_min, lat_max = roi_box
            roi_mask = (
                (longitude >= lon_min) & (longitude <= lon_max) &
                (latitude >= lat_min) & (latitude <= lat_max)
            )

            rows, cols = np.where(roi_mask)
            if len(rows) > 0:
                row_slice = slice(rows.min(), rows.max() + 1)
                col_slice = slice(cols.min(), cols.max() + 1)
                roi_slice = (row_slice, col_slice)

                # crop the mask alongside the flags, so the two stay aligned and
                # the mask can be combined with the flag test below
                l2_flags = l2_flags[roi_slice]
                roi_mask = roi_mask[roi_slice]
            else:
                roi_mask = None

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

    # the corners of the cropping rectangle that lie outside the box -- without
    # this the saved granule reaches well beyond the ROI it was cropped to
    if roi_mask is not None:
        water_mask &= roi_mask

    if verbose:
        total = l2_flags.size
        print(f'[INFO] - flag breakdown (fraction of scene set, before combining):')
        for flag in reject_flags:
            if flag in name_to_bit:
                frac = ((l2_flags & int(name_to_bit[flag])) != 0).mean()
                print(f'           {flag:<12s} {100 * frac:6.2f}%')
        if roi_mask is not None:
            print(f'           {"outside ROI":<12s} {100 * (~roi_mask).mean():6.2f}%')
        print(f'[INFO] - kept {water_mask.sum()} / {total} pixels '
              f'({100 * water_mask.mean():.2f}%) as usable water')

    return water_mask, l2_flags, roi_slice


def save_masked_reflectance(pace_full_file, water_mask, product, l2_flags=None,
                            roi_slice=None, output_dir=None, complevel=4,
                            reject_flags=None):
    '''
    Extract the geophysical variables of interest from a PACE OCI L2 file, apply
    the water mask (rejected pixels set to NaN), and write the result to a
    compressed netCDF file via xarray. If roi_slice is provided, crop the data
    to only that spatial region.

    Works for any of the OBPG L2 suites -- SFREFL (`rhos`), AOP (`Rrs`) or IOP
    (`aph`, `adg`, `bbp`) -- since they share the group layout and flag scheme.

    Parameters
    ----------
    pace_full_file : str, Path, or list/tuple thereof
        Path to the downloaded PACE L2 netCDF file (or the list returned by
        earthaccess.download(), in which case the first entry is used).
    water_mask : numpy.ndarray of bool
        Mask from extract_water_pixels(), True where the pixel is usable water.
    product : str
        Key into `products`, naming which suite this file belongs to. Selects the
        variables to keep and is recorded in the output attrs.
    l2_flags : numpy.ndarray, optional
        Raw flag field from extract_water_pixels(), saved into the output.
    roi_slice : tuple of slices, optional
        Row and column slices from extract_water_pixels() to crop to ROI region.
    output_dir : str, optional
        Directory to write the compressed file to. Defaults to the same
        directory as pace_full_file.
    complevel : int
        zlib compression level passed to xarray's to_netcdf encoding.

    Returns
    -------
    str
        Path to the saved compressed, water-masked netCDF file.
    '''
    if isinstance(pace_full_file, (list, tuple)):
        pace_full_file = pace_full_file[0]

    keep_variables = products[product][2]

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

        # Slice to ROI if provided
        if roi_slice is not None:
            # Get the actual dimension names from the first variable
            first_var = geo_ds[present[0]]
            dim_rows, dim_cols = first_var.dims[:2]
            isel_dict = {dim_rows: roi_slice[0], dim_cols: roi_slice[1]}

            data_vars = {name: geo_ds[name].isel(isel_dict) for name in present}
            latitude = nav_ds['latitude'].isel(isel_dict)
            longitude = nav_ds['longitude'].isel(isel_dict)
        else:
            data_vars = {name: geo_ds[name] for name in present}
            latitude = nav_ds['latitude']
            longitude = nav_ds['longitude']

        # Products disagree on what the band dimension is called -- SFREFL `rhos`
        # uses `wavelength_3d`, AOP `Rrs` uses `wavelength`. Standardise on
        # `wavelength_3d` so downstream code is product-agnostic.
        band_dims = {v.dims[-1] for v in data_vars.values() if v.ndim == 3}

        # keep the raw flags so the mask can be redefined later without re-downloading
        if l2_flags is not None:
            first_var = data_vars[present[0]]
            flags_da = xr.DataArray(l2_flags, dims=first_var.dims[:2])
            # carry flag_meanings / flag_masks so the saved field is self-describing
            flags_da.attrs.update(geo_ds['l2_flags'].attrs)
            data_vars['l2_flags'] = flags_da

        out_ds = xr.Dataset(
            data_vars,
            coords={
                'latitude': (latitude.dims, latitude.values),
                'longitude': (longitude.dims, longitude.values),
            },
        )
        # what was actually applied, which is not save_reject_flags for every
        # suite -- a file that misreports its own mask is very hard to debug
        out_ds.attrs['reject_flags'] = ' '.join(reject_flags or save_reject_flags)
        out_ds.attrs['product'] = product

        for dim in band_dims:
            n = out_ds.sizes[dim]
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

        mask_da = xr.DataArray(water_mask, dims=out_ds[present[0]].dims[:2])
        for name in present:
            out_ds[name] = out_ds[name].where(mask_da)

        if output_dir is None:
            output_dir = os.path.dirname(pace_full_file)
        base = os.path.splitext(os.path.basename(pace_full_file))[0]
        output_path = os.path.join(output_dir, f'{base}_water.nc')

        encoding = {name: {'zlib': True, 'complevel': complevel} for name in out_ds.data_vars}
        out_ds.to_netcdf(output_path, encoding=encoding)

    return output_path


def plot_rgb_composite(water_nc_file, figure_dir, bands_nm=(645.0, 555.0, 440.0),
                       high_pct=99.0, gamma=0.5):
    """
    True-colour quicklook of a saved scene, regridded onto the ROI and drawn on
    the same projection as the abundance maps.

    Projected rather than plotted on pixel indices, for the reasons in
    working-notes/design_notes.md: an OCI swath is stored south-to-north and
    skewed in lon/lat, so a raw imshow comes out upside down and on a different
    frame for every granule. Sharing `visualize_owt`'s grid means an RGB and its
    abundance panels line up cell for cell and can be read side by side.

    645/555/440 nm is the usual OCI true-colour triple. All three channels share
    one scale, from 0 to the `high_pct` percentile over the whole cube -- 0 is
    the physically right floor for a reflectance, and a shared ceiling keeps the
    channels' relative magnitudes, which is what carries the colour. Stretching
    each channel to its own range instead makes CDOM-rich water come out violet,
    by lifting the genuinely dark blue band to match green.

    `gamma` < 1 then lifts the mid-tones. Water is dark, so without it the scene
    is nearly black.

    Works on SFREFL (`rhos`) or AOP (`Rrs`). SFREFL is the better source: it is
    downloaded keeping land and cloud (config.product_reject_flags), so the
    result is a readable scene rather than a ribbon of water on black.
    """
    import cartopy.crs as ccrs

    import visualize_owt as vo

    ds = xr.open_dataset(water_nc_file)
    variable = 'rhos' if 'rhos' in ds else 'Rrs'
    wavelengths = ds['wavelength_3d'].values

    bands = [int(np.argmin(np.abs(wavelengths - nm))) for nm in bands_nm]
    rgb = ds[variable].values[:, :, bands]

    # regrid before stretching, so the percentile is taken over the pixels that
    # actually appear on the map rather than over ones the ROI will discard
    gridded, extent = vo.regrid_to_roi(rgb, ds['latitude'].values,
                                       ds['longitude'].values)

    finite = np.isfinite(gridded)
    high = np.nanpercentile(gridded[finite], high_pct) if finite.any() else 1.0
    out = np.clip(gridded / high, 0, 1) ** gamma if high > 0 else np.zeros_like(gridded)

    # imshow needs RGBA to leave unobserved cells transparent; painting them
    # black instead would hide the coastline the axes draws underneath
    rgba = np.zeros(out.shape[:2] + (4,))
    rgba[:, :, :3] = np.nan_to_num(out)
    rgba[:, :, 3] = finite.any(axis=2)

    base = os.path.basename(water_nc_file).replace('_water.nc', '')
    # a single map, so graticule labels are safe here -- the constrained-layout
    # clash that keeps them off the abundance grids needs neighbouring panels
    # explicit margins rather than constrained layout: cartopy draws graticule
    # labels outside the axes, which constrained layout does not account for --
    # and saving tight to recover them crops them mid-digit instead
    fig, axis = plt.subplots(figsize=(vo.column_width_in * 0.6,
                                      vo.map_row_height_in(cols=1.7)),
                             subplot_kw={'projection': vo.map_projection()})
    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.10, top=0.82)
    vo.setup_map_axis(axis, labels=True)
    axis.imshow(rgba, extent=extent, transform=ccrs.PlateCarree(),
                origin='upper', zorder=2, interpolation='nearest')
    # suptitle rather than set_title: a GeoAxes is resized to its projection's
    # aspect after the title is placed, which leaves an axes title stranded
    # outside the saved figure
    fig.suptitle(f'{variable} RGB {"/".join(f"{nm:.0f}" for nm in bands_nm)} nm\n{base}',
                 fontsize=10)

    rgb_dir = os.path.join(figure_dir, 'rgb')
    os.makedirs(rgb_dir, exist_ok=True)
    rgb_path = os.path.join(rgb_dir, f'{base}_rgb.png')
    fig.savefig(rgb_path, dpi=config.figure_dpi)
    plt.show()
    plt.close(fig)
    print(f'[INFO] - Saved RGB composite to {rgb_path}')
    return rgb_path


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
        if exact_date:
            day, hour = int(date[8:10]), int(date[11:13])
            datetime_range_list.append((f'{year}-{month:02d}-{day}T{hour}:00:01Z',
                                        f'{year}-{month:02d}-{day}T{hour}:59:59Z'))
        else:
            datetime_range_list.append((f'{year}-{month:02d}-01T00:00:01Z',
                                    f'{year}-{month:02d}-{last_day}T23:59:59Z'))

    # login to earthaccess
    auth = earthaccess.login(persist=True)

    # get cut out data for each datetime range
    for i in range(len(datetime_range_list)):
        tspan = (datetime_range_list[i][0], datetime_range_list[i][1])
        bbox = (target_longitude-1, target_latitude-1, target_longitude+1, target_latitude+1)

        # the first product picks the granule; the rest follow its timestamp
        lead_product = download_products[0]
        lead_short_name, lead_version, _ = products[lead_product]

        results = earthaccess.search_data(
            short_name=lead_short_name,
            version=lead_version,
            temporal=tspan,
            bounding_box=bbox,
        )
        print(f'[INFO] - {date_list[i][:7]}: {len(results)} granules found')

        if not len(results):
            print(f'[WARN] - no granules for {date_list[i][:7]}, skipping.')
            continue

        best_capture_idx = select_best_granule(results, target_latitude, target_longitude,
                                               roi_box=roi_box)
        stem = os.path.basename(results[best_capture_idx].data_links()[0]).split('.L2.')[0]

        for product in download_products:
            short_name, version, _ = products[product]
            granule = (results[best_capture_idx] if product == lead_product
                       else sibling_granule(short_name, version, stem, tspan, bbox))
            if granule is None:
                print(f'[WARN] - no {product} granule for {stem}, skipping.')
                continue

            product_path = os.path.join(download_path, product)
            filename = os.path.basename(granule.data_links()[0])[:-3] + '_water.nc'

            if os.path.exists(os.path.join(product_path, filename)) and not overwrite_existing:
                print(f'[INFO] - {filename} already exists, skipping download.')
                continue
            full_pace_file = earthaccess.download(granule, local_path=product_path)

            # Each product computes its own ROI slice from its own navigation
            # data. The three share a granule grid so the slices come out
            # identical, and doing it per product keeps every file internally
            # consistent without plumbing a slice between them.
            # SFREFL keeps land and cloud, the science suites do not -- see
            # config.product_reject_flags
            water_mask, l2_flags, roi_slice = extract_water_pixels(
                full_pace_file, reject_flags=config.reject_flags_for(product),
                roi_box=roi_box)
            if product == lead_product:
                plt.figure()
                plt.title(f'Water Mask for {filename}')
                plt.imshow(water_mask)
                plt.colorbar()
                plt.show()

            output_path = save_masked_reflectance(
                full_pace_file, water_mask, product, l2_flags=l2_flags,
                roi_slice=roi_slice, output_dir=product_path,
                reject_flags=config.reject_flags_for(product))
            print(f'[INFO] - Saved masked {product} to {output_path}')

            if product == rgb_product:
                plot_rgb_composite(output_path, figure_dir)

            # drop the full-size netcdf now that the compressed copy is saved
            original_file = (full_pace_file[0] if isinstance(full_pace_file, (list, tuple))
                             else full_pace_file)
            os.remove(original_file)


# Allow running in both script and interactive environments
try:
    __IPYTHON__
    main()
except NameError:
    if __name__ == "__main__":
        main()