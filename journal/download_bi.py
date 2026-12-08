'''
Download the simulated training data of Bi & Hieronymi (2024) from Zenodo.
'''

# %% imports
import hashlib
import os
import urllib.request

import config

# %% download

os.makedirs(config.bi_path, exist_ok=True)

if not os.path.exists(config.bi_file):
    print(f'downloading {config.bi_url} (1.2 GB)...')
    urllib.request.urlretrieve(config.bi_url, config.bi_file)

md5 = hashlib.md5()
with open(config.bi_file, 'rb') as f:
    for chunk in iter(lambda: f.read(2**24), b''):
        md5.update(chunk)
assert md5.hexdigest() == config.bi_md5, f'checksum mismatch for {config.bi_file}'
print(f'{config.bi_file} ok')
