#!/usr/bin/env python
"""v2 — Pack FAST-segmented synthetic volumes into an H5 ready for run_inference.py.

Format: keys '00000', '00001', ... each is float32 3D volume of seg labels {0,1,2,3}.
Also writes pair_ids.txt mapping index -> pair_id (so we can match GT for metrics).
"""
import os, h5py, nibabel as nib, numpy as np
from pathlib import Path

fast_dir = Path('/project/detectanomaly/training/repos/StRegA/results_v2/synth_test/fast')
h5_out   = Path('/project/detectanomaly/training/repos/StRegA/results_v2/synth_test/synth_t1_fast.h5')
ids_out  = Path('/project/detectanomaly/training/repos/StRegA/results_v2/synth_test/pair_ids.txt')

segs = sorted(fast_dir.glob('synth_*_seg.nii.gz'))
print(f'Packing {len(segs)} segs')
with h5py.File(h5_out, 'w') as f, open(ids_out, 'w') as ftxt:
    for i, s in enumerate(segs):
        pair = s.name.replace('_seg.nii.gz', '')
        v = nib.load(str(s)).get_fdata().astype(np.float32)
        f.create_dataset(f'{i:05d}', data=v, compression='gzip', compression_opts=4)
        ftxt.write(f'{i:05d}\t{pair}\n')
    f.attrs['source'] = 'v2 synthetic test (paper Sec 3.3.1) FAST -t 1 -n 3'
    f.attrs['total_volumes'] = len(segs)
print(f'Wrote {h5_out}\nWrote {ids_out}')
