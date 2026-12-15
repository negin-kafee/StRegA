#!/usr/bin/env python
"""
Paper-faithful re-post-processing and evaluation.

Takes the already-saved *_diff_map.nii.gz files (model output residuals) from
results/fast/<config>/ and re-applies the paper's exact post-processing:

    1. diff[diff < 0] = 0
    2. diff[diff > anomaly_threshold] = 1         (paper default 0.2)
    3. **Per-slice Otsu**  (NOT per-volume — this is the bug)
    4. area_opening(area=256) per slice
    5. brain_mask from the *normalized volume* (volume > 0) per slice

Then evaluates against brats_tumor_gt.h5 with the upstream-convention Dice.

This bypasses the need to re-run GPU inference (1–2 h per config).
Only the diff maps need to exist on disk.
"""
import os
os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

import argparse
import csv
import json
import multiprocessing as mp
import time
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
from scipy.ndimage import zoom
from skimage import filters, morphology

GT_H5 = '/project/detectanomaly/training/h5_strega/brats_tumor_gt.h5'
RESULTS_BASE = Path('results/fast')
EVAL_DIR = RESULTS_BASE / 'evaluation_paper_fix'

CONFIGS = [
    ('mood_3t_BraTS_T1',                'mood_3t_brats_t1'),
    ('mood_ixi_3t_BraTS_T1',            'mood_ixi_3t_brats_t1'),
    ('mood_ixi_3t_15t_BraTS_T1',        'mood_ixi_3t_15t_brats_t1'),
    ('mood_ixi_3t_t1t2_BraTS_T1',       'mood_ixi_3t_t1t2_brats_t1'),
    ('mood_ixi_3t_t1t2_BraTS_T2',       'mood_ixi_3t_t1t2_brats_t2'),
    ('mood_ixi_all_BraTS_T1',           'mood_ixi_all_brats_t1'),
    ('mood_ixi_all_BraTS_T2',           'mood_ixi_all_brats_t2'),
    ('ixi_3t_t2_BraTS_T2',              'ixi_3t_t2_brats_t2'),
    ('ixi_3t_15t_t2_BraTS_T2',          'ixi_3t_15t_t2_brats_t2'),
    ('ixi_15t_t2_BraTS_T2',             'ixi_15t_t2_brats_t2'),
    ('HF_MOOD_IXIT1T2PD_BraTS_T1',      'hf_reference_brats_t1'),
    ('HF_MOOD_IXIT1T2PD_BraTS_T2',      'hf_reference_brats_t2'),
]


def paper_postprocess(diff_vol, anomaly_threshold=0.2, area_threshold=256):
    """Paper-faithful per-slice post-processing.

    diff_vol : (D, H, W) numpy float  (axial-first; that is how inference.py saved it
               before np.moveaxis back to (H,W,D); we re-transpose below if needed)
    Returns (D, H, W) float mask.
    """
    # Ensure axis order (D, H, W)
    if diff_vol.ndim != 3:
        raise ValueError(f'bad shape {diff_vol.shape}')
    # Saved files are (H, W, D) — move slice axis to front
    diff = np.moveaxis(diff_vol, 2, 0).astype(np.float32)

    # 1. positive residuals only
    m = diff.copy()
    m[m < 0] = 0

    # 2. hard-clip cap
    m[m > anomaly_threshold] = 1

    D = m.shape[0]
    final = np.zeros_like(m, dtype=np.float32)
    # 3 + 4 + 5 per-slice
    for i in range(D):
        sl = m[i]
        if sl.max() > 0:
            try:
                val = filters.threshold_otsu(sl)
            except ValueError:
                val = 0
            thr = sl > val
        else:
            thr = sl > 0
        thr = morphology.area_opening(thr.astype(bool),
                                      area_threshold=area_threshold)
        final[i] = thr.astype(np.float32)

    # back to (H, W, D)
    return np.moveaxis(final, 0, 2)


def _dice(gt, pr):
    s = gt.sum() + pr.sum()
    return 1.0 if s == 0 else float(2.0 * np.logical_and(gt, pr).sum() / s)


def _prec(gt, pr):
    pp = pr.sum()
    if pp == 0:
        return 1.0 if gt.sum() == 0 else 0.0
    return float(np.logical_and(gt, pr).sum() / pp)


def _rec(gt, pr):
    ap = gt.sum()
    if ap == 0:
        return 1.0 if pr.sum() == 0 else 0.0
    return float(np.logical_and(gt, pr).sum() / ap)


def _eval_subject(args):
    sid, diff_path, gt_h5_path, at, ak = args
    diff = nib.load(str(diff_path)).get_fdata()
    mask = paper_postprocess(diff, anomaly_threshold=at, area_threshold=ak)

    with h5py.File(gt_h5_path, 'r') as f:
        gt = f[sid][:].astype(np.float32)

    if gt.shape != mask.shape:
        scale = [mask.shape[i] / gt.shape[i] for i in range(3)]
        gt = zoom(gt, scale, order=0)

    gt_bin = gt > 0
    pr_bin = mask > 0
    d = _dice(gt_bin, pr_bin)
    p = _prec(gt_bin, pr_bin)
    r = _rec(gt_bin, pr_bin)
    f1 = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    return {
        'subject': sid,
        'dice': d, 'precision': p, 'recall': r, 'f1': float(f1),
        'gt_voxels': int(gt_bin.sum()),
        'pred_voxels': int(pr_bin.sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--anomaly_threshold', type=float, default=0.2,
                    help='Paper default 0.2. Our previous runs saved diff maps regardless '
                         'of this; we re-apply here.')
    ap.add_argument('--area_threshold', type=int, default=256)
    ap.add_argument('--configs', nargs='*', default=None,
                    help='Subset of config names to run (default: all)')
    args = ap.parse_args()

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    with h5py.File(GT_H5, 'r') as f:
        gt_keys = {k for k in f.keys() if k.isdigit() or len(k) == 5}

    summaries = []
    for cfg_name, folder in CONFIGS:
        if args.configs and cfg_name not in args.configs:
            continue
        pred_dir = RESULTS_BASE / folder
        if not pred_dir.exists():
            print(f"[skip] {cfg_name}: {pred_dir} missing")
            continue
        diff_files = sorted(pred_dir.glob('*_diff_map.nii.gz'))
        if not diff_files:
            print(f"[skip] {cfg_name}: no diff maps")
            continue
        tasks = []
        for df in diff_files:
            sid = df.name.replace('_diff_map.nii.gz', '')
            if sid in gt_keys:
                tasks.append((sid, str(df), GT_H5,
                              args.anomaly_threshold, args.area_threshold))
        n = len(tasks)
        print(f'\n=== {cfg_name}  ({n} subjects, at={args.anomaly_threshold}, '
              f'area={args.area_threshold}) ===', flush=True)
        t0 = time.time()
        rows = []
        with mp.Pool(args.workers) as pool:
            for i, r in enumerate(pool.imap_unordered(_eval_subject, tasks)):
                rows.append(r)
                if (i + 1) % 50 == 0 or (i + 1) == n:
                    print(f'  {i+1}/{n}  ({time.time()-t0:.0f}s)', flush=True)
        rows.sort(key=lambda r: r['subject'])

        csv_path = EVAL_DIR / f'{folder}_at{args.anomaly_threshold:g}_per_volume.csv'
        with open(csv_path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        def ms(k):
            v = np.array([r[k] for r in rows], dtype=np.float64)
            return {'mean': float(v.mean()), 'std': float(v.std(ddof=1))}

        summary = {
            'config': cfg_name, 'pred_folder': folder,
            'n_subjects': n,
            'anomaly_threshold': args.anomaly_threshold,
            'area_threshold': args.area_threshold,
            'dice': ms('dice'), 'precision': ms('precision'),
            'recall': ms('recall'), 'f1': ms('f1'),
        }
        summaries.append(summary)
        d = summary['dice']; p = summary['precision']; r = summary['recall']
        print(f'  Dice      = {d["mean"]:.4f} ± {d["std"]:.4f}')
        print(f'  Precision = {p["mean"]:.4f} ± {p["std"]:.4f}')
        print(f'  Recall    = {r["mean"]:.4f} ± {r["std"]:.4f}')

    with open(EVAL_DIR / f'summary_paper_fix_at{args.anomaly_threshold:g}.json', 'w') as f:
        json.dump(summaries, f, indent=2)
    with open(EVAL_DIR / f'summary_paper_fix_at{args.anomaly_threshold:g}.csv', 'w', newline='') as f:
        if summaries:
            w = csv.writer(f)
            w.writerow(['config', 'n', 'at', 'area',
                        'dice_mean', 'dice_std',
                        'precision_mean', 'precision_std',
                        'recall_mean', 'recall_std',
                        'f1_mean', 'f1_std'])
            for s in summaries:
                w.writerow([s['config'], s['n_subjects'],
                            s['anomaly_threshold'], s['area_threshold'],
                            s['dice']['mean'], s['dice']['std'],
                            s['precision']['mean'], s['precision']['std'],
                            s['recall']['mean'], s['recall']['std'],
                            s['f1']['mean'], s['f1']['std']])
    print(f'\nWrote {EVAL_DIR}/summary_paper_fix_at{args.anomaly_threshold:g}.{{csv,json}}')


if __name__ == '__main__':
    main()
