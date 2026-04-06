#!/usr/bin/env python
"""
Final Evaluation: All 10 configurations with volumetric Dice (matching paper methodology).

The StRegA paper (Chatterjee et al., 2022) computes:
- Dice coefficient per 3D volume (whole subject)
- Reports mean ± std across all test subjects

This script evaluates all 10 configurations and produces a results table.
"""

import nibabel as nib
import numpy as np
import h5py
from pathlib import Path
from scipy.ndimage import zoom
import json
import csv
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')


def volumetric_dice(gt_vol, pred_vol, non_seg_score=1.0):
    """Compute Dice coefficient between two 3D binary volumes."""
    gt = gt_vol.astype(bool)
    pred = pred_vol.astype(bool)
    im_sum = gt.sum() + pred.sum()
    if im_sum == 0:
        return non_seg_score
    intersection = np.logical_and(gt, pred).sum()
    return 2.0 * intersection / im_sum


def precision(gt_vol, pred_vol):
    gt = gt_vol.astype(bool)
    pred = pred_vol.astype(bool)
    tp = np.logical_and(gt, pred).sum()
    pp = pred.sum()
    if pp == 0:
        return 1.0 if gt.sum() == 0 else 0.0
    return tp / pp


def recall(gt_vol, pred_vol):
    gt = gt_vol.astype(bool)
    pred = pred_vol.astype(bool)
    tp = np.logical_and(gt, pred).sum()
    ap = gt.sum()
    if ap == 0:
        return 1.0 if pred.sum() == 0 else 0.0
    return tp / ap


def evaluate_config(pred_dir, gt_h5_path):
    """Evaluate a single configuration: volumetric Dice per subject."""
    pred_dir = Path(pred_dir)
    if not pred_dir.exists():
        print(f"  WARNING: {pred_dir} does not exist!")
        return None

    pred_files = sorted(pred_dir.glob('*_anomaly_mask.nii.gz'))
    if len(pred_files) == 0:
        print(f"  WARNING: No prediction files in {pred_dir}")
        return None

    gt_h5 = h5py.File(gt_h5_path, 'r')
    gt_keys = sorted([k for k in gt_h5.keys() if k.isdigit()])

    dice_scores = []
    prec_scores = []
    rec_scores = []

    for pred_file in pred_files:
        subj_id = pred_file.name.split('_')[0]
        if subj_id not in gt_keys:
            continue

        pred = nib.load(str(pred_file)).get_fdata()
        gt = gt_h5[subj_id][:].astype(np.float32)

        # Handle size mismatch (predictions 256x256, GT 240x240)
        if pred.shape != gt.shape:
            scale = [gt.shape[i] / pred.shape[i] for i in range(len(gt.shape))]
            pred = zoom(pred, scale, order=1)

        pred_bin = (pred > 0).astype(bool)
        gt_bin = (gt > 0).astype(bool)

        dice_scores.append(volumetric_dice(gt_bin, pred_bin))
        prec_scores.append(precision(gt_bin, pred_bin))
        rec_scores.append(recall(gt_bin, pred_bin))

    gt_h5.close()

    if len(dice_scores) == 0:
        return None

    return {
        'n_subjects': len(dice_scores),
        'dice_mean': float(np.mean(dice_scores)),
        'dice_std': float(np.std(dice_scores)),
        'dice_median': float(np.median(dice_scores)),
        'dice_min': float(np.min(dice_scores)),
        'dice_max': float(np.max(dice_scores)),
        'precision_mean': float(np.mean(prec_scores)),
        'precision_std': float(np.std(prec_scores)),
        'recall_mean': float(np.mean(rec_scores)),
        'recall_std': float(np.std(rec_scores)),
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Final evaluation: volumetric Dice for all configurations')
    parser.add_argument('--results_dir', type=str, default='results/fast', help='Directory with prediction subdirs')
    parser.add_argument('--gt', type=str, required=True, help='Path to binary tumor GT HDF5 file (brats_tumor_gt.h5)')
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    gt_tumor = args.gt

    # All 10 configurations: (model_name, test_set, prediction_folder)
    evaluations = [
        # T1 models → BraTS T1
        ('mood_3t',             'BraTS_T1', 'mood_3t_brats_t1'),
        ('mood_ixi_3t',        'BraTS_T1', 'mood_ixi_3t_brats_t1'),
        ('mood_ixi_3t_15t',    'BraTS_T1', 'mood_ixi_3t_15t_brats_t1'),
        ('mood_ixi_3t_t1t2',   'BraTS_T1', 'mood_ixi_3t_t1t2_brats_t1'),

        # T2 models → BraTS T2
        ('ixi_3t_t2',          'BraTS_T2', 'ixi_3t_t2_brats_t2'),
        ('ixi_15t_t2',         'BraTS_T2', 'ixi_15t_t2_brats_t2'),
        ('ixi_3t_15t_t2',      'BraTS_T2', 'ixi_3t_15t_t2_brats_t2'),
        ('mood_ixi_3t_t1t2',   'BraTS_T2', 'mood_ixi_3t_t1t2_brats_t2'),

        # All-data model → BraTS T1 and T2
        ('mood_ixi_all',       'BraTS_T1', 'mood_ixi_all_brats_t1'),
        ('mood_ixi_all',       'BraTS_T2', 'mood_ixi_all_brats_t2'),
    ]

    all_results = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("=" * 100)
    print("FINAL EVALUATION - Volumetric Dice (Paper Methodology)")
    print("=" * 100)
    print(f"GT: {gt_tumor}")
    print(f"Predictions: {results_dir}")
    print()

    for model, test, pred_folder in evaluations:
        pred_path = results_dir / pred_folder
        print(f"Evaluating {model} → {test} ({pred_folder})...")
        r = evaluate_config(pred_path, gt_tumor)
        if r:
            r['model'] = model
            r['test_set'] = test
            r['pred_dir'] = pred_folder
            all_results.append(r)
            print(f"  Dice: {r['dice_mean']:.4f} ± {r['dice_std']:.4f}  "
                  f"Recall: {r['recall_mean']:.4f}  "
                  f"Precision: {r['precision_mean']:.4f}  "
                  f"N={r['n_subjects']}")
        else:
            print(f"  SKIPPED")

    # Save JSON
    json_path = f'results/fast/evaluation_final_{timestamp}.json'
    with open(json_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    # Save CSV
    csv_path = f'results/fast/evaluation_final_{timestamp}.csv'
    if all_results:
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
            writer.writeheader()
            writer.writerows(all_results)

    # Print summary table
    print()
    print("=" * 120)
    print(f"{'Model':<22} {'Test':<10} {'Dice Mean':>10} {'Dice Std':>10} "
          f"{'Dice Med':>10} {'Recall':>10} {'Precision':>10} {'N':>5}")
    print("-" * 120)

    # Sort by test set, then dice
    for r in sorted(all_results, key=lambda x: (x['test_set'], -x['dice_mean'])):
        print(f"{r['model']:<22} {r['test_set']:<10} {r['dice_mean']:>10.4f} "
              f"{r['dice_std']:>10.4f} {r['dice_median']:>10.4f} "
              f"{r['recall_mean']:>10.4f} {r['precision_mean']:>10.4f} "
              f"{r['n_subjects']:>5}")

    print("=" * 120)
    print()

    # Paper comparison
    print("Paper reference: StRegA on BraTS T2 = 0.642 ± 0.101 (80 subjects)")
    print(f"Note: Your evaluation uses 346 subjects with correct binary tumor GT.")
    print()
    print(f"Results saved to:\n  {json_path}\n  {csv_path}")


if __name__ == '__main__':
    main()
