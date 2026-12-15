"""Two norm/cohort variants: HF master, BraTS T2, thr=0.2, area=256. Slice Dice.

Variant selected by flags:
  --norm zscore                  -> per-volume zero-mean/unit-variance (paper 3.2.1)
  --subset 80 --subset_seed 0    -> random 80-subject cohort (paper 80-vol test set)
Slice Dice is computed in native frame over tumour-bearing GT slices only.
"""
import os
import sys
import time
import argparse

import numpy as np
import h5py
import torch
import torch.nn.functional as F
from skimage import morphology, filters

sys.path.insert(0, '/project/detectanomaly/training/repos/StRegA')
os.chdir('/project/detectanomaly/training/repos/StRegA')

from inference import preprocess_volume_from_array, load_model_from_huggingface

ap = argparse.ArgumentParser()
ap.add_argument('--input', default='/project/detectanomaly/training/h5_strega/brats_t2_fast.h5')
ap.add_argument('--gt', default='/project/detectanomaly/training/h5_strega/brats_tumor_gt.h5')
ap.add_argument('--norm', default='minmax', choices=['minmax', 'zscore'])
ap.add_argument('--subset', type=int, default=0, help='0 = all subjects')
ap.add_argument('--subset_seed', type=int, default=0)
ap.add_argument('--anomaly_threshold', type=float, default=0.2)
ap.add_argument('--area_threshold', type=int, default=256)
ap.add_argument('--tag', default='variant')
args = ap.parse_args()

# z-scored FAST maps drive latent logvar so negative that scale underflows to 0;
# allow Normal(mu, 0) (deterministic sample = mu) instead of crashing.
torch.distributions.Distribution.set_default_validate_args(False)

device = torch.device('cuda:0')
model = load_model_from_huggingface(device)
model.eval()


def minmax_norm(v):
    flat = v.view(v.shape[0], 1, -1)
    mn = flat.min(2, keepdim=True).values
    mx = flat.max(2, keepdim=True).values
    valid = mx != 0
    norm = torch.where(valid, (flat - mn) / torch.where(valid, mx, torch.ones_like(mx)), flat).view(v.shape)
    return torch.nan_to_num(norm, nan=0.0)


def zscore_norm(v):
    return (v - v.mean()) / torch.clamp(v.std(), min=1e-8)


def to_axial_first(vol):
    return np.moveaxis(vol, -1, 0) if vol.shape[-1] < vol.shape[0] else vol


gt_h5 = h5py.File(args.gt, 'r', swmr=True)
with h5py.File(args.input, 'r', swmr=True) as f:
    keys = sorted([k for k in f.keys() if not k.startswith('_')])
if args.subset:
    rng = np.random.default_rng(args.subset_seed)
    sel = rng.permutation(len(keys))[:args.subset]
    keys = sorted([keys[i] for i in sel])

slice_dices = []
t0 = time.time()
for n, k in enumerate(keys, start=1):
    with h5py.File(args.input, 'r', swmr=True) as f:
        vol = f[k][...]
    v, _ = preprocess_volume_from_array(vol)          # (D,1,256,256), raw labels
    v_dev = v.to(device)
    raw_np = v_dev.detach().cpu().numpy()             # brain mask source (pre-norm)
    x = zscore_norm(v_dev) if args.norm == 'zscore' else minmax_norm(v_dev)

    with torch.no_grad():
        recon, _ = model(x)
    score = np.clip(recon.float().cpu().numpy() - x.cpu().numpy(), 0, None)

    brain_mask = raw_np > 0
    s_thr = score.copy()
    s_thr[s_thr > args.anomaly_threshold] = 1
    thr = np.zeros_like(s_thr, dtype=bool)
    for i in range(s_thr.shape[0]):
        slc = s_thr[i, 0]
        if slc.max() > 0:
            try:
                thr[i, 0] = slc > filters.threshold_otsu(slc)
            except Exception:
                thr[i, 0] = slc > 0
    final = np.zeros_like(thr, dtype=bool)
    for i in range(thr.shape[0]):
        final[i, 0] = morphology.area_opening(thr[i, 0], area_threshold=args.area_threshold)
    final[~brain_mask] = 0

    if k not in gt_h5:
        continue
    gt_native = to_axial_first(gt_h5[k][...])
    Dn, hn, wn = gt_native.shape
    D_min = min(final.shape[0], Dn)
    pred_t = torch.from_numpy(final[:D_min].astype(np.float32))     # (D,1,256,256)
    pred_native = F.interpolate(pred_t, size=(hn, wn), mode='nearest')[:, 0].numpy() > 0.5
    gt_b = gt_native[:D_min] > 0
    for i in range(D_min):
        g = gt_b[i]
        if not g.any():                                # tumour-bearing slices only
            continue
        p = pred_native[i]
        s = p.sum() + g.sum()
        slice_dices.append(1.0 if s == 0 else 2.0 * (p & g).sum() / s)

    if n % 25 == 0 or n <= 3:
        print(f'  [{n}/{len(keys)}] slices={len(slice_dices)} elapsed={time.time()-t0:.0f}s', flush=True)

gt_h5.close()
d = np.array(slice_dices)
q1, med, q3 = np.percentile(d, [25, 50, 75])
print(f'\n=== {args.tag} | norm={args.norm} | subjects={len(keys)} | slices={len(d)} ===')
print(f'slice Dice  median [IQR] = {med:.4f} [{q1:.4f}-{q3:.4f}]   mean +/- SD = {d.mean():.4f} +/- {d.std():.4f}')
