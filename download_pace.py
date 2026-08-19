# %% imports
import earthaccess
import numpy as np
import os
import netCDF4 as nc
import xarray as xr
import matplotlib.pyplot as plt


# %% definitions and configurations

target = 'belgium'

download_path = '/home/ariaa/smallSatLab/data/PACE' # path to download pace data to

pace_data_format = 'l2' # 'l1b' or 'l2' data to download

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
overwrite_existing = False


if target == 'belgium':
    target_latitude = 51.4586389
    target_longitude= 2.6763889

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
else:
    print(f'[ERROR] - Target {target} not recognized. Please choose a valid target.')

# %% funcitons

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


def save_masked_reflectance(pace_full_file, water_mask, l2_flags=None, output_dir=None, complevel=4):
    '''
    Extract the surface reflectance variable from a PACE OCI L2 SFREFL file,
    apply the water mask (rejected pixels set to NaN), and write the result
    to a compressed netCDF file via xarray.

    The raw `l2_flags` field is stored alongside the reflectance so the mask can
    be recomputed with a different set of reject_flags later, without having to
    re-download the ~423 MB source granule.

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

        reflectance = geo_ds['rhos']

        # broadcast the (lines, pixels) water mask across any remaining (eg wavelength) dims
        mask_da = xr.DataArray(water_mask, dims=reflectance.dims[:2])
        masked_reflectance = reflectance.where(mask_da)

        data_vars = {'rhos': masked_reflectance}

        # keep the raw flags so the mask can be redefined later without re-downloading
        if l2_flags is not None:
            flags_da = xr.DataArray(l2_flags, dims=reflectance.dims[:2])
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
        if 'wavelength_3d' in band_ds:
            out_ds = out_ds.assign_coords(wavelength_3d=band_ds['wavelength_3d'].values)
        elif 'wavelength' in band_ds:
            out_ds = out_ds.assign_coords(wavelength=band_ds['wavelength'].values)

        if output_dir is None:
            output_dir = os.path.dirname(pace_full_file)
        base = os.path.splitext(os.path.basename(pace_full_file))[0]
        output_path = os.path.join(output_dir, f'{base}_water.nc')

        encoding = {'rhos': {'zlib': True, 'complevel': complevel}}
        if 'l2_flags' in out_ds:
            encoding['l2_flags'] = {'zlib': True, 'complevel': complevel}
        out_ds.to_netcdf(output_path, encoding=encoding)

    return output_path


# %% main

def main():

    print(f'[INFO] - Captures to download  {len(date_list)}')


    # set ranges to start and end of the day
    datetime_range_list = []
    for date in date_list:
        datetime_range_list.append((date + 'T00:00:01Z', date + 'T23:59:59Z'))

    # login to earthaccess
    auth = earthaccess.login(persist=True)

    # get cut out data for each datetime range
    for i in range(len(datetime_range_list)):
        tspan = (datetime_range_list[i][0], datetime_range_list[i][1])
        bbox = (target_longitude-1, target_latitude-1, target_longitude+1, target_latitude+1)

        results = earthaccess.search_data(
            short_name="PACE_OCI_L2_SFREFL",
            version="3.1",
            temporal=tspan,
            bounding_box=bbox,
        )
        print(results)


        scores = np.zeros(len(results))
        for j in range(len(results)):
            # retrieve the bounding box latitides and longitudes
            bbox = results[j]['umm']['SpatialExtent']['HorizontalSpatialDomain']['Geometry']['GPolygons'][0]['Boundary']['Points']
            # calculate the distance from the target latitude and longitude to the bounding box points
            for point in bbox:
                a = point['Latitude'] - target_latitude
                b = point['Longitude'] - target_longitude
                scores[j] += np.sqrt(a**2 + b**2)
        # choose the capture with the lowest score, since this gives the most centered point
        # why the center gives the lowest score: https://stackoverflow.com/questions/4609846/find-point-which-sum-of-distances-to-set-of-other-points-is-minimal
        best_capture_idx = np.argmin(scores)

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
        plt.title(f'Water Mask for {date_list[i]}')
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