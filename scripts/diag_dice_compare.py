#!/usr/bin/env python
"""Diagnose why evaluate_fast.py (0.70 Dice) and evaluate_upstream.py (0.07 Dice) disagree on identical files."""
import numpy as np, h5py, nibabel as nib
from pathlib import Path
from scipy.ndimage import zoom

PRED_DIR = Path('results/fast/mood_ixi_3t_t1t2_brats_t2')
GT_H5 = '/project/detectanomaly/training/h5_strega/brats_tumor_gt.h5'

pred_files = sorted(PRED_DIR.glob('*_anomaly_mask.nii.gz'))[:5]
with h5py.File(GT_H5, 'r') as f:
    gt_keys = set(f.keys())
    print(f"GT keys sample: {sorted(gt_keys)[:3]}  total={len(gt_keys)}")
    for pf in pred_files:
        sid_a = pf.name.split('_')[0]
        sid_b = pf.name.replace('_anomaly_mask.nii.gz', '')
        pred = nib.load(str(pf)).get_fdata()
        gt = f[sid_a][:].astype(np.float32)
        print(f"\n=== {pf.name} ===")
        print(f"  sid_fast={sid_a!r}  sid_upstream={sid_b!r}  in_gt_keys={sid_a in gt_keys}")
        print(f"  pred.shape={pred.shape}  dtype={pred.dtype}  nonzero={int((pred>0).sum())}  sum={float(pred.sum()):.0f}")
        print(f"  gt.shape  ={gt.shape}  dtype={gt.dtype}  nonzero={int((gt>0).sum())}  sum={float(gt.sum()):.0f}")

        # Method A: evaluate_fast.py convention (resize pred to GT, bilinear)
        predA = pred.copy()
        if predA.shape[:2] != gt.shape[:2]:
            scale = [gt.shape[i]/predA.shape[i] for i in range(3)]
            predA = zoom(predA, scale, order=1)
        pA = (predA > 0).astype(np.float32)
        gA = gt  # not binarized (but GT is already 0/1)
        inter = float((pA * gA).sum())
        diceA = 2*inter / (pA.sum()+gA.sum()+1e-8)
        print(f"  A(fast): pred.shape after resize={predA.shape}  pred_nonzero={int(pA.sum())}  gt_nonzero={int(gA.sum())}  inter={inter:.0f}  Dice={diceA:.4f}")

        # Method B: evaluate_upstream.py convention (resize GT to pred, nearest)
        predB = pred.copy()
        gtB = gt.copy()
        if gtB.shape != predB.shape:
            scale = [predB.shape[i]/gtB.shape[i] for i in range(3)]
            gtB = zoom(gtB, scale, order=0)
        gB = (gtB > 0).astype(bool)
        pB = (predB > 0).astype(bool)
        s = gB.sum()+pB.sum()
        diceB = 1.0 if s==0 else 2*float(np.logical_and(gB, pB).sum())/s
        print(f"  B(upstream): gt.shape after resize={gtB.shape}  pred_nonzero={int(pB.sum())}  gt_nonzero={int(gB.sum())}  inter={int(np.logical_and(gB,pB).sum())}  Dice={diceB:.4f}")

        # Method C: no resize — what if shapes already match?
        if pred.shape == gt.shape:
            print(f"  (shapes already match — no resize needed)")
        else:
            # Method D: resize pred to GT with nearest (most conservative)
            predD = pred.copy()
            scale = [gt.shape[i]/predD.shape[i] for i in range(3)]
            predD = zoom(predD, scale, order=0)
            pD = (predD > 0).astype(bool)
            gD = (gt > 0).astype(bool)
            s = gD.sum()+pD.sum()
            diceD = 1.0 if s==0 else 2*float(np.logical_and(gD,pD).sum())/s
            print(f"  D(pred→gt nearest): pred_nonzero={int(pD.sum())}  gt_nonzero={int(gD.sum())}  Dice={diceD:.4f}")
