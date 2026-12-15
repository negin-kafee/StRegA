#!/usr/bin/env python
"""
Upstream/paper-faithful evaluator for StRegA BraTS results.

Reads the already post-processed binary masks saved by inference.py
(``*_anomaly_mask.nii.gz`` — Otsu + area_opening(256) + brain mask applied)
and compares them to the BraTS tumor GT (``brats_tumor_gt.h5``).

Matches the conventions of Chatterjee et al. (CiBM 2022) and the upstream
``evaluate.py``:

    - Predicted mask is the post-processed binary volume (not the raw diff).
    - GT is resized to prediction shape with nearest-neighbor (order=0).
    - Dice, Precision, Recall, F1 aggregated as **mean ± std** over subjects.
    - Empty∩empty slices/volumes contribute Dice=1.0 (upstream convention).

Usage
-----
    python scripts/evaluate_upstream.py [--workers 8]

Outputs
-------
    results/fast/evaluation_upstream/
        {config}_per_volume.csv         # per-subject metrics
        summary_upstream.json           # aggregate mean±std per config
        summary_upstream.csv            # same as json, flat table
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

GT_H5 = '/project/detectanomaly/training/h5_strega/brats_tumor_gt.h5'
RESULTS_BASE = Path('results/fast')
EVAL_DIR = RESULTS_BASE / 'evaluation_upstream'

# (config_name, predictions_folder_name)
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
    # Paper reference (HF master checkpoint)
    ('HF_MOOD_IXIT1T2PD_BraTS_T1',      'hf_reference_brats_t1'),
    ('HF_MOOD_IXIT1T2PD_BraTS_T2',      'hf_reference_brats_t2'),
]


# ───────────────────────── Metric helpers (upstream conventions) ────────

def _dice(gt_bin, pr_bin):
    s = gt_bin.sum() + pr_bin.sum()
    if s == 0:
        return 1.0  # upstream: empty∩empty → 1.0
    return float(2.0 * np.logical_and(gt_bin, pr_bin).sum() / s)


def _precision(gt_bin, pr_bin):
    pp = pr_bin.sum()
    if pp == 0:
        return 1.0 if gt_bin.sum() == 0 else 0.0
    return float(np.logical_and(gt_bin, pr_bin).sum() / pp)


def _recall(gt_bin, pr_bin):
    ap = gt_bin.sum()
    if ap == 0:
        return 1.0 if pr_bin.sum() == 0 else 0.0
    return float(np.logical_and(gt_bin, pr_bin).sum() / ap)


def _f1(p, r):
    return 0.0 if (p + r) == 0 else float(2 * p * r / (p + r))


# ───────────────────────── Per-subject worker ───────────────────────────

def _eval_subject(args):
    sid, pred_path, gt_h5_path = args
    pred = nib.load(str(pred_path)).get_fdata()
    with h5py.File(gt_h5_path, 'r') as f:
        gt = f[sid][:].astype(np.float32)

    # Resize GT to prediction shape with nearest-neighbor (paper convention)
    if gt.shape != pred.shape:
        scale = [pred.shape[i] / gt.shape[i] for i in range(3)]
        gt = zoom(gt, scale, order=0)

    gt_bin = (gt > 0).astype(bool)
    pr_bin = (pred > 0).astype(bool)

    d = _dice(gt_bin, pr_bin)
    p = _precision(gt_bin, pr_bin)
    r = _recall(gt_bin, pr_bin)
    return {
        'subject': sid,
        'dice': d,
        'precision': p,
        'recall': r,
        'f1': _f1(p, r),
        'gt_voxels': int(gt_bin.sum()),
        'pred_voxels': int(pr_bin.sum()),
    }


# ───────────────────────── Main ─────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    with h5py.File(GT_H5, 'r') as f:
        gt_keys = {k for k in f.keys() if k.isdigit() or len(k) == 5}

    all_summaries = []

    for config_name, pred_folder in CONFIGS:
        pred_dir = RESULTS_BASE / pred_folder
        if not pred_dir.exists():
            print(f"[skip] {config_name}: {pred_dir} missing")
            continue

        mask_files = sorted(pred_dir.glob('*_anomaly_mask.nii.gz'))
        tasks = []
        for mf in mask_files:
            sid = mf.name.replace('_anomaly_mask.nii.gz', '')
            if sid in gt_keys:
                tasks.append((sid, str(mf), GT_H5))

        n = len(tasks)
        if n == 0:
            print(f"[skip] {config_name}: no matched subjects")
            continue

        print(f"\n{'=' * 70}")
        print(f"  {config_name}  ({n} subjects)")
        print(f"{'=' * 70}", flush=True)

        rows = []
        t0 = time.time()
        with mp.Pool(args.workers) as pool:
            for i, row in enumerate(pool.imap_unordered(_eval_subject, tasks)):
                rows.append(row)
                if (i + 1) % 50 == 0 or (i + 1) == n:
                    print(f"    {i + 1}/{n}  ({time.time() - t0:.0f}s)",
                          flush=True)

        rows.sort(key=lambda r: r['subject'])

        # Per-volume CSV
        csv_path = EVAL_DIR / f'{pred_folder}_per_volume.csv'
        with open(csv_path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        # Aggregate: mean ± std (upstream-style)
        def ms(key):
            v = np.array([r[key] for r in rows], dtype=np.float64)
            return {'mean': float(v.mean()), 'std': float(v.std(ddof=1))}

        summary = {
            'config': config_name,
            'pred_folder': pred_folder,
            'n_subjects': n,
            'dice':      ms('dice'),
            'precision': ms('precision'),
            'recall':    ms('recall'),
            'f1':        ms('f1'),
        }
        all_summaries.append(summary)

        d, p, r, f1 = summary['dice'], summary['precision'], summary['recall'], summary['f1']
        print(f"  Dice      = {d['mean']:.4f} ± {d['std']:.4f}")
        print(f"  Precision = {p['mean']:.4f} ± {p['std']:.4f}")
        print(f"  Recall    = {r['mean']:.4f} ± {r['std']:.4f}")
        print(f"  F1        = {f1['mean']:.4f} ± {f1['std']:.4f}")

    # Global summary
    with open(EVAL_DIR / 'summary_upstream.json', 'w') as f:
        json.dump(all_summaries, f, indent=2)

    with open(EVAL_DIR / 'summary_upstream.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['config', 'n', 'dice_mean', 'dice_std',
                    'precision_mean', 'precision_std',
                    'recall_mean', 'recall_std',
                    'f1_mean', 'f1_std'])
        for s in all_summaries:
            w.writerow([
                s['config'], s['n_subjects'],
                s['dice']['mean'], s['dice']['std'],
                s['precision']['mean'], s['precision']['std'],
                s['recall']['mean'], s['recall']['std'],
                s['f1']['mean'], s['f1']['std'],
            ])

    print(f"\n{'=' * 70}")
    print(f"Saved → {EVAL_DIR / 'summary_upstream.json'}")
    print(f"Saved → {EVAL_DIR / 'summary_upstream.csv'}")
    print(f"{'=' * 70}")


if __name__ == '__main__':
    main()
