#!/usr/bin/env python
"""Re-evaluate saved anomaly masks with connected-components postproc:
  - keep top-K largest 3D blobs
  - or filter by min component size
Reports Dice (per-vol with non_seg=1.0) under each variant.
"""
import os, glob, argparse
import numpy as np, h5py, nibabel as nib
from scipy import ndimage as ndi

ap = argparse.ArgumentParser()
ap.add_argument('--masks_dir', required=True)
ap.add_argument('--gt', default='/project/detectanomaly/training/h5_strega/brats_tumor_gt.h5')
ap.add_argument('--limit', type=int, default=0)
args = ap.parse_args()

def crop_pad_gt_to_256(gt):
    if gt.shape[-1] < gt.shape[0]:
        gt = np.moveaxis(gt, -1, 0)
    D, h, w = gt.shape
    out = np.zeros((D, 256, 256), dtype=gt.dtype)
    dh = (256 - h)//2; dw = (256 - w)//2
    out[:, dh:dh+h, dw:dw+w] = gt
    return out

def dice(p, g):
    p = p.astype(bool); g = g.astype(bool)
    s = int(p.sum()) + int(g.sum())
    if s == 0:
        return 1.0
    return 2.0 * float((p & g).sum()) / s

def topk_blobs_3d(mask, k):
    if mask.sum() == 0 or k <= 0:
        return mask
    lab, n = ndi.label(mask, structure=np.ones((3,3,3), dtype=bool))
    if n == 0:
        return mask
    sizes = ndi.sum(mask, lab, index=np.arange(1, n+1))
    keep = np.argsort(sizes)[::-1][:k] + 1
    return np.isin(lab, keep)

def topk_blobs_2d(mask, k):
    """per-slice top-k 2D components."""
    out = np.zeros_like(mask)
    for i in range(mask.shape[0]):
        sl = mask[i]
        if sl.sum() == 0:
            continue
        lab, n = ndi.label(sl)
        if n == 0:
            continue
        sizes = ndi.sum(sl, lab, index=np.arange(1, n+1))
        keep = np.argsort(sizes)[::-1][:k] + 1
        out[i] = np.isin(lab, keep)
    return out

def min_size_filter_3d(mask, min_size):
    if mask.sum() == 0:
        return mask
    lab, n = ndi.label(mask, structure=np.ones((3,3,3), dtype=bool))
    if n == 0:
        return mask
    sizes = ndi.sum(mask, lab, index=np.arange(1, n+1))
    keep = np.where(sizes >= min_size)[0] + 1
    return np.isin(lab, keep)

gt_h5 = h5py.File(args.gt, 'r', swmr=True)
files = sorted(glob.glob(os.path.join(args.masks_dir, '*_anomaly_mask.nii.gz')))
if args.limit:
    files = files[:args.limit]

variants = {
    'baseline (no CC)': lambda m: m,
    'top-1 blob 3D':     lambda m: topk_blobs_3d(m, 1),
    'top-2 blobs 3D':    lambda m: topk_blobs_3d(m, 2),
    'top-3 blobs 3D':    lambda m: topk_blobs_3d(m, 3),
    'top-5 blobs 3D':    lambda m: topk_blobs_3d(m, 5),
    'min-size 100 3D':   lambda m: min_size_filter_3d(m, 100),
    'min-size 500 3D':   lambda m: min_size_filter_3d(m, 500),
    'min-size 1000 3D':  lambda m: min_size_filter_3d(m, 1000),
    'top-1 per-slice 2D': lambda m: topk_blobs_2d(m, 1),
    'top-2 per-slice 2D': lambda m: topk_blobs_2d(m, 2),
}

scores = {k: [] for k in variants}
sizes_kept = []
for fp in files:
    key = os.path.basename(fp).split('_')[0]
    if key not in gt_h5:
        continue
    pred = nib.load(fp).get_fdata().astype(bool)
    pred = np.moveaxis(pred, -1, 0)
    gt = np.array(gt_h5[key])
    gt = crop_pad_gt_to_256(gt).astype(bool)
    D = min(pred.shape[0], gt.shape[0])
    pred = pred[:D]; gt = gt[:D]
    for name, fn in variants.items():
        scores[name].append(dice(fn(pred), gt))

print(f'masks_dir={args.masks_dir}  N={len(scores["baseline (no CC)"])}')
print(f'{"variant":24s}  {"mean":>7s}  {"median":>7s}  {"std":>7s}')
for name in variants:
    arr = np.array(scores[name])
    print(f'{name:24s}  {arr.mean():.4f}  {np.median(arr):.4f}  {arr.std():.4f}')
