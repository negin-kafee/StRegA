"""HF master model on BraTS T2 FAST: paper-frame Dice (thr=0.2, area=256, per-slice
Otsu, brain-mask gating, native-frame eval) PLUS residual-sign polarity per subject.

Answers two questions in one source-aligned pass:
  (a) clean per-subject Dice CSV at anomaly_threshold=0.2, area_threshold=256
  (b) signed mean residual (recon - input) inside vs outside the GT tumour, so we
      can tell whether the anomaly is under- or over-reconstructed.

GT alignment is done by shared h5 key (NOT positional folder index), so it cannot
be misaligned the way a sorted-glob index mapping can.
"""
import os
import sys
import csv
import time
import argparse

import numpy as np
import h5py
import torch
import torch.nn.functional as F
from skimage import morphology, filters

sys.path.insert(0, '/project/detectanomaly/training/repos/StRegA')
os.chdir('/project/detectanomaly/training/repos/StRegA')

from inference import (preprocess_volume_from_array,
                       load_model_from_huggingface,
                       load_model_from_checkpoint)

ap = argparse.ArgumentParser()
ap.add_argument('--input', default='/project/detectanomaly/training/h5_strega/brats_t2_fast.h5')
ap.add_argument('--gt', default='/project/detectanomaly/training/h5_strega/brats_tumor_gt.h5')
ap.add_argument('--output', default='results/hf_paper_polarity_t2')
ap.add_argument('--csv', default='results/hf_paper_polarity_t2/per_subject.csv')
ap.add_argument('--checkpoint', default=None,
                help='Local .pth.tar checkpoint. If unset, loads HF master model.')
ap.add_argument('--fmap_sizes', type=int, nargs='+', default=[16, 64, 256, 1024])
ap.add_argument('--z_dim', type=int, default=1024)
ap.add_argument('--anomaly_threshold', type=float, default=0.2)
ap.add_argument('--area_threshold', type=int, default=256)
ap.add_argument('--residual_sign', default='recon_minus_input',
                choices=['recon_minus_input', 'input_minus_recon'],
                help='Which sign convention to use for the positive-clipped mask.')
ap.add_argument('--limit', type=int, default=0)
args = ap.parse_args()

os.makedirs(args.output, exist_ok=True)
os.makedirs(os.path.dirname(args.csv), exist_ok=True)

device = torch.device('cuda:0')
if args.checkpoint:
    print(f'Loading local checkpoint: {args.checkpoint} fmap={args.fmap_sizes} z={args.z_dim}', flush=True)
    model = load_model_from_checkpoint(args.checkpoint, device,
                                       fmap_sizes=tuple(args.fmap_sizes), z_dim=args.z_dim)
else:
    print('Loading HF master model...', flush=True)
    model = load_model_from_huggingface(device)
model.eval()


def per_slice_norm(v):
    flat = v.view(v.shape[0], 1, -1)
    mn = flat.min(2, keepdim=True).values
    mx = flat.max(2, keepdim=True).values
    valid = mx != 0
    norm = torch.where(valid, (flat - mn) / torch.where(valid, mx, torch.ones_like(mx)), flat).view(v.shape)
    return torch.nan_to_num(norm, nan=0.0)


def dice(pred_b, gt_b):
    p = pred_b.astype(bool)
    g = gt_b.astype(bool)
    inter = (p & g).sum()
    s = p.sum() + g.sum()
    if s == 0:
        return 1.0
    return 2.0 * inter / s


def to_axial_first(vol):
    if vol.shape[-1] < vol.shape[0]:
        return np.moveaxis(vol, -1, 0)
    return vol


gt_h5 = h5py.File(args.gt, 'r', swmr=True)

with h5py.File(args.input, 'r', swmr=True) as f:
    keys = sorted([k for k in f.keys() if not k.startswith('_')])
if args.limit:
    keys = keys[:args.limit]

rows = []
dice_scores = []
resid_in_all = []
resid_out_all = []
pos_polarity = 0
n_with_gt = 0
t0 = time.time()

for n, k in enumerate(keys, start=1):
    with h5py.File(args.input, 'r', swmr=True) as f:
        vol = f[k][...]

    v, _ = preprocess_volume_from_array(vol)   # (D,1,256,256)
    v_dev = v.to(device)
    x = per_slice_norm(v_dev)

    with torch.no_grad():
        recon, _ = model(x)
    recon = recon.float()

    x_np = x.detach().cpu().numpy()
    recon_np = recon.detach().cpu().numpy()
    signed = recon_np - x_np                    # (D,1,256,256) recon - input

    # ----- polarity vs GT (measured in 256 frame, GT crop/padded to match) -----
    resid_in = resid_out = float('nan')
    d = float('nan')
    if k in gt_h5:
        n_with_gt += 1
        gt_native = to_axial_first(gt_h5[k][...])
        Dn, hn, wn = gt_native.shape

        # Resize the signed residual to native frame (bilinear) for polarity + a
        # native-frame binary mask for Dice.
        D_pred = signed.shape[0]
        D_min = min(D_pred, Dn)
        gt_b = (gt_native[:D_min] > 0)

        signed_t = torch.from_numpy(signed[:D_min].astype(np.float32))  # (D,1,256,256)
        signed_native = F.interpolate(signed_t, size=(hn, wn), mode='bilinear',
                                      align_corners=False)[:, 0].numpy()  # (D,hn,wn)
        brain_native = signed_native != 0  # non-zero residual ~ in-brain proxy
        if gt_b.any():
            resid_in = float(signed_native[gt_b].mean())
        out_mask = brain_native & (~gt_b)
        if out_mask.any():
            resid_out = float(signed_native[out_mask].mean())
        if not np.isnan(resid_in):
            resid_in_all.append(resid_in)
            if resid_in > 0:
                pos_polarity += 1
        if not np.isnan(resid_out):
            resid_out_all.append(resid_out)

    # ----- paper-frame binary mask (thr=0.2 clamp, per-slice Otsu, area open) ---
    if args.residual_sign == 'recon_minus_input':
        score = np.clip(signed, 0, None)
    else:
        score = np.clip(-signed, 0, None)

    brain_mask = x_np > 0
    s_thr = score.copy()
    s_thr[s_thr > args.anomaly_threshold] = 1  # paper hard clamp

    thr = np.zeros_like(s_thr, dtype=bool)
    for i in range(s_thr.shape[0]):
        slc = s_thr[i, 0]
        if slc.max() > 0:
            try:
                val = filters.threshold_otsu(slc)
                thr[i, 0] = slc > val
            except Exception:
                thr[i, 0] = slc > 0

    final = np.zeros_like(thr, dtype=bool)
    for i in range(thr.shape[0]):
        final[i, 0] = morphology.area_opening(thr[i, 0], area_threshold=args.area_threshold)
    final[~brain_mask] = 0

    # ----- native-frame Dice -----
    if k in gt_h5:
        gt_native = to_axial_first(gt_h5[k][...])
        Dn, hn, wn = gt_native.shape
        D_min = min(final.shape[0], Dn)
        pred_t = torch.from_numpy(final[:D_min].astype(np.float32))  # (D,1,256,256)
        pred_native = F.interpolate(pred_t, size=(hn, wn), mode='nearest')[:, 0].numpy() > 0.5
        gt_b = (gt_native[:D_min] > 0)
        d = dice(pred_native, gt_b)
        dice_scores.append(d)

    rows.append({
        'subject': k,
        'dice': f'{d:.6f}',
        'mean_resid_in_gt': f'{resid_in:.6f}',
        'mean_resid_out_gt': f'{resid_out:.6f}',
    })

    if n % 25 == 0 or n <= 5:
        rm = np.nanmean(dice_scores) if dice_scores else float('nan')
        print(f'  [{n}/{len(keys)}] {k} dice={d:.4f} resid_in={resid_in:.4f} '
              f'rolling_dice={rm:.4f} elapsed={time.time()-t0:.0f}s', flush=True)

gt_h5.close()

with open(args.csv, 'w', newline='') as fp:
    w = csv.DictWriter(fp, fieldnames=['subject', 'dice', 'mean_resid_in_gt', 'mean_resid_out_gt'])
    w.writeheader()
    w.writerows(rows)

arr = np.array(dice_scores)
rin = np.array(resid_in_all)
rout = np.array(resid_out_all)
print('\n' + '=' * 70)
print(f'INPUT   : {args.input}')
print(f'MODEL   : {"HF master" if not args.checkpoint else args.checkpoint}')
print(f'FRAME   : thr={args.anomaly_threshold} area={args.area_threshold} sign={args.residual_sign}')
print(f'CSV     : {args.csv}')
print('-' * 70)
print(f'DICE    : N={len(arr)}  mean={arr.mean():.4f}  std={arr.std():.4f}  median={np.median(arr):.4f}')
print(f'          (paper T2 target = 0.642 +/- 0.101)')
print('-' * 70)
print('POLARITY (signed residual = recon - input):')
print(f'  mean residual INSIDE  tumour = {rin.mean():+.4f}  (over {len(rin)} subjects)')
print(f'  mean residual OUTSIDE tumour = {rout.mean():+.4f}  (in-brain)')
print(f'  subjects with POSITIVE mean residual inside tumour = {pos_polarity}/{n_with_gt} '
      f'({100.0*pos_polarity/max(n_with_gt,1):.1f}%)')
if rin.mean() > 0:
    print('  => residual mostly POSITIVE inside tumour (recon > input): the model OVER-')
    print('     reconstructs the lesion region. `recon - input` is the correct sign; an')
    print('     abs() would only add outside-tumour noise. Flipping to input-recon would hurt.')
else:
    print('  => residual mostly NEGATIVE inside tumour (input > recon): under-reconstruction.')
    print('     `input - recon` (or abs) is the correct sign here.')
print('=' * 70)
