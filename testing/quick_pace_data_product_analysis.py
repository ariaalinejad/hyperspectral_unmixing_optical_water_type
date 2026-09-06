# %%
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import os

core_path = '/home/ariaa/smallSatLab/data/PACE/baltic_sea_owt_dataset'

# %% open aph
x = xr.open_dataset(os.path.join(core_path, 'IOP/PACE_OCI.20251115T100923.L2.OC_IOP.V3_2_water.nc'))
y = x.aph.values

print(x)

# look at spatial extent

# print(y.shape)
# keep_0 = np.isnan(y).all(axis=(1,2))
# keep_1 = np.isnan(y).all(axis=(0,2))
# keep_3 = np.isnan(y).all(axis=(0,1))
# y = y[~keep_0,:,:]
# y = y[:,~keep_1,:]
# y = y[:,:,~keep_3]
# print(y.shape)
# plt.imshow(y[:,:,10])
# plt.show()


# look at spectra

y = y.reshape(-1,y.shape[2])
keep = np.isnan(y).any(axis=1)
y = y[~keep]
plt.title('iop phytoplankton absorption spectra')
plt.plot(y[0,:])
plt.plot(y[100,:])
plt.plot(y[200,:])
plt.plot(y[300,:])
plt.show()

# %% open chlor_a
name_str = 'PACE_OCI.20250630T111438.L2.OC_BGC.V3_2_water'
x = xr.open_dataset(os.path.join(core_path, f'BGC/{name_str}.nc'))
y = x.chlor_a.values

print(x)
plt.title(f'chlor_a {name_str[9:17]}')
plt.imshow(y)

# %% open Rrs
name_str = 'PACE_OCI.20251115T100923.L2.OC_AOP.V3_2_water'
x = xr.open_dataset(os.path.join(core_path, f'AOP/{name_str}.nc'))


print(x)
