#!/usr/bin/env python
"""Rebuild brats_t2_fast.h5 from fast_T2_v2 (FAST run with correct -t 2).

H5 format: keys "00000".."00345" in sorted BraTS subject order, each dataset is
the integer segmentation map {0,1,2,3} as float32, shape matches the raw nifti.
The original brats_t2_fast.h5 (built from fast_T2 with -t 1) is backed up to
brats_t2_fast.h5.wrongT1.bak before being replaced.
"""
import os, sys, shutil
import nibabel as nib
import numpy as np
import h5py

RAW_DIR = '/project/detectanomaly/datasets/BraTS/raw'
FAST_DIR = '/project/detectanomaly/datasets/BraTS/fast_T2_v2'
OUT_H5 = '/project/detectanomaly/training/h5_strega/brats_t2_fast.h5'
BACKUP = OUT_H5 + '.wrongT1.bak'

subs = sorted(os.listdir(RAW_DIR))
assert len(subs) == 346, f'expected 346 subjects, got {len(subs)}'

# sanity: all seg niftis exist
missing = [s for s in subs if not os.path.isfile(f'{FAST_DIR}/{s}_t2_seg.nii.gz')]
if missing:
    print(f'MISSING {len(missing)} seg niftis, aborting. First: {missing[:5]}')
    sys.exit(1)

# verify FAST was run with -t 2 by checking the first subject's class-mean intensities
s0 = subs[0]
raw0 = nib.load(f'{RAW_DIR}/{s0}/{s0}_t2.nii.gz').get_fdata()
seg0 = nib.load(f'{FAST_DIR}/{s0}_t2_seg.nii.gz').get_fdata()
means = {c: float(raw0[seg0 == c].mean()) for c in (1, 2, 3)}
print(f'Sanity ({s0}) class-mean raw T2 intensities: {means}')
if not (means[1] > means[2] > means[3]):
    print('WARNING: expected c1>c2>c3 (CSF brightest) for T2; got otherwise. Continuing anyway.')

if os.path.isfile(OUT_H5) and not os.path.isfile(BACKUP):
    print(f'Backing up existing H5 to {BACKUP}')
    shutil.move(OUT_H5, BACKUP)

with h5py.File(OUT_H5, 'w') as f:
    for i, s in enumerate(subs):
        seg = nib.load(f'{FAST_DIR}/{s}_t2_seg.nii.gz').get_fdata().astype(np.float32)
        f.create_dataset(f'{i:05d}', data=seg, compression='gzip', compression_opts=4)
        if (i + 1) % 50 == 0:
            print(f'  wrote {i+1}/{len(subs)}')
    f.attrs['description'] = '3D volumes with 5-digit keys at root level'
    f.attrs['format'] = 'StRegA-compatible'
    f.attrs['source'] = 'BraTS2020 T2, FSL FAST -t 2 -n 3 (fast_T2_v2)'
    f.attrs['total_volumes'] = len(subs)

print(f'Wrote {OUT_H5}')
