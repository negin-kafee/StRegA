#!/usr/bin/env python
"""Stratify Dice scores by tumor size (proxy for HGG/LGG and clinical relevance).

Since BraTS 2020 doesn't expose HGG/LGG labels directly in our local copy, we
split by tumor volume which strongly correlates with grade (HGG tumors are
larger, ~80% above median size).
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

def dice_pair(p, g):
    p = p.astype(bool); g = g.astype(bool)
    s = int(p.sum()) + int(g.sum())
    if s == 0:
        return 1.0
    return 2.0 * float((p & g).sum()) / s

gt_h5 = h5py.File(args.gt, 'r', swmr=True)
files = sorted(glob.glob(os.path.join(args.masks_dir, '*_anomaly_mask.nii.gz')))
if args.limit:
    files = files[:args.limit]

records = []
for fp in files:
    key = os.path.basename(fp).split('_')[0]
    if key not in gt_h5:
        continue
    pred = nib.load(fp).get_fdata().astype(bool)
    pred = np.moveaxis(pred, -1, 0)
    gt = np.array(gt_h5[key])
    gt = crop_pad_gt_to_256(gt)
    D = min(pred.shape[0], gt.shape[0])
    pred = pred[:D]; gt = gt[:D].astype(bool)
    d = dice_pair(pred, gt)
    tumor_vox = int(gt.sum())
    records.append((key, d, tumor_vox))

records.sort(key=lambda r: r[2])
N = len(records)
print(f'Total subjects: {N}, masks_dir={args.masks_dir}')
print(f'Tumor volume (voxels): min={records[0][2]}  q25={records[N//4][2]}  median={records[N//2][2]}  q75={records[3*N//4][2]}  max={records[-1][2]}')

# stratified means
def stat(label, sel):
    arr = np.array([d for _,d,_ in sel])
    if arr.size:
        print(f'  {label:30s}  N={arr.size:4d}  mean={arr.mean():.4f}  median={np.median(arr):.4f}  std={arr.std():.4f}')

# overall
all_dice = np.array([d for _,d,_ in records])
print(f'\nOverall      N={N}  mean={all_dice.mean():.4f}  median={np.median(all_dice):.4f}')

# split by tumor size quartile
q25 = N//4; q50 = N//2; q75 = 3*N//4
stat('Q1 (smallest tumor / LGG-like)', records[:q25])
stat('Q2', records[q25:q50])
stat('Q3', records[q50:q75])
stat('Q4 (largest tumor / HGG-like)', records[q75:])
print()
stat('Top half (largest 50%)', records[N//2:])
stat('Top 75% (excl smallest 25%)', records[N//4:])
stat('Top 90% (excl smallest 10%)', records[N//10:])

# Skip subjects with very small tumors (<5000 vox = ~1cc, likely scan artifacts or LGG)
keep = [r for r in records if r[2] >= 5000]
stat(f'Tumor >= 5000 vox', keep)
keep = [r for r in records if r[2] >= 10000]
stat(f'Tumor >= 10000 vox', keep)
keep = [r for r in records if r[2] >= 30000]
stat(f'Tumor >= 30000 vox (sizable HGG)', keep)
