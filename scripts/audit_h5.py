#!/usr/bin/env python
"""Audit all BraTS/training H5 files: count empty volumes, value ranges, shapes."""
from __future__ import annotations
import os
os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'
import sys
from pathlib import Path
import numpy as np
import h5py

BASE = Path('/project/detectanomaly/training/h5_strega')
FILES = [
    # test
    'brats_raw.h5',
    'brats_t1_fast.h5', 'brats_t1_seg.h5',
    'brats_t2_fast.h5', 'brats_t2_seg.h5',
    'brats_tumor_gt.h5',
    # training
    'mood_3t_seg.h5',
    'ixi_3t_t2_seg.h5', 'ixi_15t_t2_seg.h5', 'ixi_3t_15t_t2_seg.h5',
    'mood_ixi_3t_seg.h5', 'mood_ixi_3t_t1t2_seg.h5',
    'mood_ixi_3t_15t_seg.h5', 'mood_ixi_seg.h5',
]

print(f"{'file':28s} {'N':>4} {'empty':>6} {'shape':>16} {'dtype':>8} {'min':>6} {'max':>6} {'mean':>7} {'nz_frac':>7}")
print('-' * 100)
for fname in FILES:
    path = BASE / fname
    if not path.exists():
        print(f"{fname:28s} MISSING")
        continue
    with h5py.File(path, 'r') as f:
        keys = list(f.keys())
        # if top-level is a group with region sub-keys (MOOD-like), descend
        sample = f[keys[0]]
        if hasattr(sample, 'keys'):
            # group: probably region-keyed like 'brain'
            region = list(sample.keys())[0]
            paths = [f"{k}/{region}" for k in keys]
            shape = f[paths[0]].shape
            dtype = f[paths[0]].dtype
        else:
            paths = keys
            shape = sample.shape
            dtype = sample.dtype

        n = len(paths)
        # Sample stats from first volume
        d0 = f[paths[0]][:]
        # Count empty volumes (sum == 0)
        empty = 0
        sum_nz = 0.0
        sum_cnt = 0
        mn, mx = np.inf, -np.inf
        for p in paths:
            arr = f[p][:]
            s = float(arr.sum())
            if s == 0:
                empty += 1
            else:
                mn = min(mn, float(arr.min()))
                mx = max(mx, float(arr.max()))
                sum_nz += float((arr != 0).sum())
                sum_cnt += int(arr.size)
        nz_frac = (sum_nz / sum_cnt) if sum_cnt > 0 else 0.0
        print(f"{fname:28s} {n:>4d} {empty:>6d} {str(shape):>16s} {str(dtype):>8s} "
              f"{mn:>6.2f} {mx:>6.2f} {d0.mean():>7.2f} {nz_frac:>7.3f}")
print('\nDone.')
