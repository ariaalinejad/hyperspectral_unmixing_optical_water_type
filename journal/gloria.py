'''
GLORIA loading, adapted from ../DT8122-AriaAlinejad/src/gloria.py.
'''

import os

import numpy as np
import pandas as pd

import config

# units: ug/L, g/m3, 1/m, m
wqp_columns = ['Chla', 'TSS', 'aCDOM440', 'Secchi_depth']

meta_columns = ['Water_body_type', 'Water_type', 'Optical_stability_of_water',
                'Measurement_method', 'Dataset_ID', 'Country']


def load(qc=True):
    '''Rrs + WQP + metadata table, and the wavelengths (350-900 nm, 1 nm).'''
    rrs = pd.read_csv(os.path.join(config.gloria_path, 'GLORIA_Rrs.csv'))
    wavelengths = rrs.columns[1:].str.removeprefix('Rrs_').astype(int).to_numpy()

    meta = pd.read_csv(os.path.join(config.gloria_path, 'GLORIA_meta_and_lab.csv'),
                       low_memory=False)
    # the QC file is not row-aligned with the others and ends with an all-NaN row
    flags = pd.read_csv(os.path.join(config.gloria_path, 'GLORIA_qc_flags.csv')).dropna(subset='GLORIA_ID')

    table = (rrs
             .merge(meta[['GLORIA_ID'] + wqp_columns + meta_columns], on='GLORIA_ID')
             .merge(flags[['GLORIA_ID', 'Flagged']], on='GLORIA_ID'))
    if qc:
        table = table[table['Flagged'] == 0]
    return table, wavelengths


def spectra(table, wavelengths, band_range=config.band_range):
    '''Rrs within band_range, dropping spectra with gaps there.'''
    bands = (wavelengths >= band_range[0]) & (wavelengths <= band_range[1])
    rrs = table.filter(like='Rrs_').to_numpy()[:, bands]
    complete = np.isfinite(rrs).all(axis=1)
    return rrs[complete], table[complete], wavelengths[bands]
