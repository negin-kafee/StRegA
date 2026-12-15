#!/usr/bin/env python
"""Re-evaluate saved anomaly masks with multiple Dice conventions to find which
matches the paper's reported numbers.

Conventions tested:
  vol         : 2*|P&G| / (|P|+|G|), per volume; if both empty -> 1.0
  vol_skip    : same but skip volumes where GT is empty
  slice_all   : per-slice Dice (with non_seg=1.0), avg over ALL slices in volume,
                then mean over volumes  <-- paper convention candidate
  slice_tumor : per-slice Dice over slices that have ANY GT tumor only
  slice_pool  : pool slice Dice scores across the entire dataset, then take mean
"""
import os, sys, glob, argparse
import numpy as np, h5py, nibabel as nib

ap = argparse.ArgumentParser()
ap.add_argument('--masks_dir', required=True)
ap.add_argument('--gt', default='/project/detectanomaly/training/h5_strega/brats_tumor_gt.h5')
ap.add_argument('--limit', type=int, default=0)
args = ap.parse_args()

def crop_pad_gt_to_256(gt):
    if gt.shape[-1] < gt.shape[0]:
        gt = np.moveaxis(gt, -1, 0)
    D, h, w = gt.shape
    out = np.zeros((D,256,256), dtype=gt.dtype)
    dh=(256-h)//2; dw=(256-w)//2
    out[:, dh:dh+h, dw:dw+w] = gt
    return out

def dice_pair(p, g, non_seg=1.0):
    p = p.astype(bool); g = g.astype(bool)
    s = int(p.sum()) + int(g.sum())
    if s == 0:
        return non_seg
    return 2.0 * float((p & g).sum()) / s

gt_h5 = h5py.File(args.gt, 'r', swmr=True)
files = sorted(glob.glob(os.path.join(args.masks_dir, '*_anomaly_mask.nii.gz')))
if args.limit:
    files = files[:args.limit]

vol_d, vol_skip_d = [], []
slice_all_per_vol = []
slice_tumor_per_vol = []
slice_pool_all = []

for fp in files:
    key = os.path.basename(fp).split('_')[0]
    if key not in gt_h5:
        continue
    pred = nib.load(fp).get_fdata().astype(bool)  # (256,256,D)
    pred = np.moveaxis(pred, -1, 0)  # (D,256,256)
    gt = np.array(gt_h5[key])
    gt = crop_pad_gt_to_256(gt)
    D = min(pred.shape[0], gt.shape[0])
    pred = pred[:D]; gt = gt[:D].astype(bool)

    # vol
    vol_d.append(dice_pair(pred, gt))
    if gt.sum() > 0:
        vol_skip_d.append(dice_pair(pred, gt))

    # slice
    s_all, s_tumor = [], []
    for i in range(D):
        d = dice_pair(pred[i], gt[i], non_seg=1.0)
        s_all.append(d)
        slice_pool_all.append(d)
        if gt[i].sum() > 0:
            d_t = dice_pair(pred[i], gt[i], non_seg=0.0)
            s_tumor.append(d_t)
    slice_all_per_vol.append(float(np.mean(s_all)))
    if s_tumor:
        slice_tumor_per_vol.append(float(np.mean(s_tumor)))

def stat(name, arr):
    a = np.array(arr)
    if a.size == 0:
        print(f'{name:18s}: (empty)')
        return
    print(f'{name:18s}: N={a.size:4d}  mean={a.mean():.4f}  std={a.std():.4f}  median={np.median(a):.4f}')

print(f'masks_dir = {args.masks_dir}')
stat('vol', vol_d)
stat('vol_skip_empty', vol_skip_d)
stat('slice_all (per-vol mean, then mean)', slice_all_per_vol)
stat('slice_tumor_only (per-vol mean of tumor slices)', slice_tumor_per_vol)
stat('slice_pool_all (flat mean)', slice_pool_all)
