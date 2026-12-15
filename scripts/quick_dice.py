#!/usr/bin/env python
"""Quick Dice eval against brats_tumor_gt.h5 with progress prints."""
import sys, time
import nibabel as nib, numpy as np, h5py
from pathlib import Path
from scipy.ndimage import zoom
import warnings; warnings.filterwarnings('ignore')

GT = '/project/detectanomaly/training/h5_strega/brats_tumor_gt.h5'
RUNS = [
    ('ixi_3t_t2        ', 'results/fast/ixi_3t_t2_paperarch_brats_t2_best_midrun'),
    ('ixi_15t_t2       ', 'results/fast/ixi_15t_t2_paperarch_brats_t2_best'),
    ('ixi_3t_15t_t2    ', 'results/fast/ixi_3t_15t_t2_paperarch_brats_t2_best'),
    ('mood_3t          ', 'results/fast/mood_3t_paperarch_brats_t2_best'),
    ('mood_ixi_3t      ', 'results/fast/mood_ixi_3t_paperarch_brats_t2_best'),
    ('mood_ixi_3t_15t  ', 'results/fast/mood_ixi_3t_15t_paperarch_brats_t2_best'),
    ('mood_ixi_3t_t1t2 ', 'results/fast/mood_ixi_3t_t1t2_paperarch_brats_t2_best'),
]

with h5py.File(GT, 'r') as g:
    keys = set(g.keys())
    print(f"GT subjects: {len(keys)}", flush=True)
    # preload GTs in memory (small)
    gts = {k: g[k][()].astype(np.float32) for k in keys}

for name, d in RUNS:
    d = Path(d)
    files = sorted(d.glob('*_anomaly_mask.nii.gz'))
    if not files:
        print(f"{name}  NO FILES at {d}", flush=True); continue
    ds, rs, ps = [], [], []
    t0 = time.time()
    for i, f in enumerate(files):
        sid = f.name.split('_')[0]
        if sid not in gts: continue
        pred = nib.load(str(f)).get_fdata()
        gt = gts[sid]
        if pred.shape != gt.shape:
            pred = zoom(pred, [gt.shape[j]/pred.shape[j] for j in range(3)], order=0)
        pb = (pred > 0).astype(np.float32)
        inter = (pb * gt).sum(); sp = pb.sum(); sg = gt.sum()
        ds.append(2*inter / (sp+sg+1e-8))
        rs.append(inter / (sg+1e-8))
        ps.append(inter / (sp+1e-8) if sp > 0 else 0.0)
        if (i+1) % 50 == 0:
            print(f"  [{name}] {i+1}/{len(files)} dt={time.time()-t0:.1f}s running Dice={np.mean(ds):.4f}", flush=True)
    print(f"{name}  Dice={np.mean(ds):.4f}±{np.std(ds):.4f}  Rec={np.mean(rs):.4f}  Prec={np.mean(ps):.4f}  N={len(ds)}", flush=True)
