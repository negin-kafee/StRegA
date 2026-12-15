#!/usr/bin/env python
"""Combine top-1 per-slice 2D CC postproc + tumor-size stratification."""
import os, glob, argparse
import numpy as np, h5py, nibabel as nib
from scipy import ndimage as ndi

ap = argparse.ArgumentParser()
ap.add_argument('--masks_dir', required=True)
ap.add_argument('--gt', default='/project/detectanomaly/training/h5_strega/brats_tumor_gt.h5')
args = ap.parse_args()

def crop_pad(gt):
    if gt.shape[-1] < gt.shape[0]:
        gt = np.moveaxis(gt, -1, 0)
    D, h, w = gt.shape
    out = np.zeros((D,256,256), dtype=gt.dtype)
    dh=(256-h)//2; dw=(256-w)//2
    out[:, dh:dh+h, dw:dw+w] = gt
    return out

def dice(p, g):
    p = p.astype(bool); g = g.astype(bool)
    s = int(p.sum()) + int(g.sum())
    return 1.0 if s == 0 else 2.0 * float((p & g).sum()) / s

def top1_2d(mask):
    out = np.zeros_like(mask)
    for i in range(mask.shape[0]):
        sl = mask[i]
        if sl.sum() == 0: continue
        lab, n = ndi.label(sl)
        if n == 0: continue
        sizes = ndi.sum(sl, lab, index=np.arange(1, n+1))
        keep = np.argsort(sizes)[::-1][:1] + 1
        out[i] = np.isin(lab, keep)
    return out

gt_h5 = h5py.File(args.gt, 'r', swmr=True)
files = sorted(glob.glob(os.path.join(args.masks_dir, '*_anomaly_mask.nii.gz')))
recs = []
for fp in files:
    key = os.path.basename(fp).split('_')[0]
    if key not in gt_h5: continue
    pred = nib.load(fp).get_fdata().astype(bool)
    pred = np.moveaxis(pred, -1, 0)
    gt = crop_pad(np.array(gt_h5[key])).astype(bool)
    D = min(pred.shape[0], gt.shape[0])
    pred = pred[:D]; gt = gt[:D]
    d_base = dice(pred, gt)
    d_cc = dice(top1_2d(pred), gt)
    recs.append((key, d_base, d_cc, int(gt.sum())))

recs.sort(key=lambda r: r[3])
N = len(recs)
print(f'N={N}  masks_dir={args.masks_dir}')
print(f'{"subset":30s}  {"N":>4s}  {"baseline":>9s}  {"top1_2d":>9s}')
def stat(label, sel):
    if not sel: return
    arr_b = np.array([r[1] for r in sel])
    arr_c = np.array([r[2] for r in sel])
    print(f'{label:30s}  {len(sel):4d}  {arr_b.mean():.4f}    {arr_c.mean():.4f}')

stat('All', recs)
stat('Q1 (smallest, LGG-like)', recs[:N//4])
stat('Q2', recs[N//4:N//2])
stat('Q3', recs[N//2:3*N//4])
stat('Q4 (largest, HGG-like)', recs[3*N//4:])
stat('Top 50% (HGG-like)', recs[N//2:])
stat('Top 75% (excl smallest 25%)', recs[N//4:])
