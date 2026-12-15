#!/usr/bin/env python
"""Evaluate at02 inference results against binary tumor GT."""

import nibabel as nib
import numpy as np
import h5py
from pathlib import Path
from scipy.ndimage import zoom
import json
from datetime import datetime

GT_H5 = '/project/detectanomaly/training/h5_strega/brats_tumor_gt.h5'
RESULTS_BASE = Path('results/fast/at02')

CONFIGS = [
    ('mood_ixi_3t_15t', 'BraTS_T1', 'mood_ixi_3t_15t_brats_t1'),
    ('ixi_3t_15t_t2',   'BraTS_T2', 'ixi_3t_15t_t2_brats_t2'),
    ('mood_ixi_all',    'BraTS_T1', 'mood_ixi_all_brats_t1'),
    ('mood_ixi_all',    'BraTS_T2', 'mood_ixi_all_brats_t2'),
]


def evaluate_model(pred_dir, gt_h5):
    pred_dir = Path(pred_dir)
    if not pred_dir.exists():
        return None
    pred_files = sorted(pred_dir.glob('*_anomaly_mask.nii.gz'))
    if len(pred_files) == 0:
        return None

    gt_keys = sorted([k for k in gt_h5.keys() if k.isdigit()])
    dice_scores = []

    for pred_file in pred_files:
        subj_id = pred_file.name.split('_')[0]
        if subj_id not in gt_keys:
            continue

        pred = nib.load(str(pred_file)).get_fdata()
        gt = gt_h5[subj_id][:].astype(np.float32)

        if pred.shape != gt.shape:
            scale = [gt.shape[i] / pred.shape[i] for i in range(3)]
            pred = zoom(pred, scale, order=0)  # nearest neighbor for binary

        pred_bin = (pred > 0.5).astype(np.float32)
        gt_bin = (gt > 0).astype(np.float32)

        intersection = np.sum(pred_bin * gt_bin)
        dice = (2 * intersection) / (np.sum(pred_bin) + np.sum(gt_bin) + 1e-8)
        dice_scores.append(dice)

    if len(dice_scores) == 0:
        return None

    return {
        'dice_avg': float(np.mean(dice_scores)),
        'dice_std': float(np.std(dice_scores)),
        'dice_median': float(np.median(dice_scores)),
        'n': len(dice_scores),
    }


def main():
    gt_h5 = h5py.File(GT_H5, 'r')
    results = {}

    print(f"{'Model':<20} {'Test':<10} {'Dice (mean±std)':<20} {'Median':<10} {'N':>5}")
    print("-" * 70)

    for model, test_set, pred_folder in CONFIGS:
        pred_dir = RESULTS_BASE / pred_folder
        r = evaluate_model(pred_dir, gt_h5)
        
        key = f"{model}_{test_set}"
        if r is None:
            print(f"{model:<20} {test_set:<10} {'NOT READY':<20}")
            continue

        results[key] = r
        print(f"{model:<20} {test_set:<10} {r['dice_avg']:.4f}±{r['dice_std']:.4f}  {r['dice_median']:.4f}  {r['n']:>5}")

    gt_h5.close()

    # Compare with old results (at=0.01) and paper
    print("\n" + "=" * 70)
    print("COMPARISON:")
    print(f"{'Model':<20} {'Test':<10} {'at=0.01':<12} {'at=0.2':<12} {'Paper':<12}")
    print("-" * 70)
    
    old_results = {
        'mood_ixi_3t_15t_BraTS_T1': 0.1969,
        'ixi_3t_15t_t2_BraTS_T2': 0.0732,
        'mood_ixi_all_BraTS_T1': 0.1543,
        'mood_ixi_all_BraTS_T2': 0.0924,
    }
    
    # Paper used BraTS 2017 (80 subjects), T1ce not T1, different checkpoints
    # But for reference: T1=0.531, T2=0.642
    paper_ref = {
        'mood_ixi_3t_15t_BraTS_T1': '~0.53*',
        'ixi_3t_15t_t2_BraTS_T2': '~0.64*',
        'mood_ixi_all_BraTS_T1': 'N/A',
        'mood_ixi_all_BraTS_T2': 'N/A',
    }
    
    for model, test_set, pred_folder in CONFIGS:
        key = f"{model}_{test_set}"
        old = old_results.get(key, None)
        new = results.get(key, None)
        paper = paper_ref.get(key, 'N/A')
        
        old_str = f"{old:.4f}" if old else "N/A"
        new_str = f"{new['dice_avg']:.4f}" if new else "N/A"
        print(f"{model:<20} {test_set:<10} {old_str:<12} {new_str:<12} {paper:<12}")
    
    print("\n* Paper values are for BraTS 2017 T1ce/T2 (80 subjects), not directly comparable")

    # Save
    out_path = RESULTS_BASE / f'evaluation_at02_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to: {out_path}")


if __name__ == '__main__':
    main()
