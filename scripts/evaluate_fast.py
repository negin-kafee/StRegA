#!/usr/bin/env python
"""Evaluate all 10 FAST inference results against ground truth."""

import nibabel as nib
import numpy as np
import h5py
from pathlib import Path
from scipy.ndimage import zoom
from sklearn.metrics import roc_auc_score
import warnings
import json
from datetime import datetime

warnings.filterwarnings('ignore')


def evaluate_model(pred_dir, gt_h5_path):
    """Evaluate predictions with all metrics using binary tumor GT."""
    pred_dir = Path(pred_dir)
    if not pred_dir.exists():
        return None
    pred_files = sorted(pred_dir.glob('*_anomaly_mask.nii.gz'))
    if len(pred_files) == 0:
        return None

    gt_h5 = h5py.File(gt_h5_path, 'r')
    gt_keys = sorted([k for k in gt_h5.keys() if k.isdigit()])

    dice_scores, recall_scores, precision_scores = [], [], []

    for pred_file in pred_files:
        subj_id = pred_file.name.split('_')[0]
        if subj_id not in gt_keys:
            continue

        pred = nib.load(str(pred_file)).get_fdata()
        # GT is already binary (0=background, 1=tumor) from brats_tumor_gt.h5
        gt = gt_h5[subj_id][:].astype(np.float32)

        if pred.shape[:2] != gt.shape[:2]:
            scale = [gt.shape[i]/pred.shape[i] for i in range(3)]
            pred = zoom(pred, scale, order=1)

        pred_bin = (pred > 0).astype(np.float32)

        intersection = np.sum(pred_bin * gt)
        dice = (2 * intersection) / (np.sum(pred_bin) + np.sum(gt) + 1e-8)
        recall = intersection / (np.sum(gt) + 1e-8)
        precision = intersection / (np.sum(pred_bin) + 1e-8) if np.sum(pred_bin) > 0 else 0

        dice_scores.append(dice)
        recall_scores.append(recall)
        precision_scores.append(precision)

    gt_h5.close()

    if len(dice_scores) == 0:
        return None

    return {
        'dice_avg': float(np.mean(dice_scores)),
        'dice_std': float(np.std(dice_scores)),
        'dice_best': float(np.max(dice_scores)),
        'dice_worst': float(np.min(dice_scores)),
        'recall': float(np.mean(recall_scores)),
        'precision': float(np.mean(precision_scores)),
        'n': len(dice_scores)
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Evaluate StRegA predictions against binary tumor GT')
    parser.add_argument('--results_dir', type=str, default='results/fast', help='Directory with prediction subdirs')
    parser.add_argument('--gt', type=str, required=True, help='Path to binary tumor GT HDF5 file (brats_tumor_gt.h5)')
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    gt_tumor = args.gt

    evaluations = [
        # T1 models → BraTS T1 (all use same binary tumor GT)
        ('mood_3t', 'BraTS_T1', 'mood_3t_brats_t1', gt_tumor),
        ('mood_ixi_3t', 'BraTS_T1', 'mood_ixi_3t_brats_t1', gt_tumor),
        ('mood_ixi_3t_15t_fixed', 'BraTS_T1', 'mood_ixi_3t_15t_fixed_brats_t1', gt_tumor),
        ('mood_ixi_3t_t1t2', 'BraTS_T1', 'mood_ixi_3t_t1t2_brats_t1', gt_tumor),

        # T2 models → BraTS T2 (all use same binary tumor GT)
        ('ixi_3t_t2', 'BraTS_T2', 'ixi_3t_t2_brats_t2', gt_tumor),
        ('ixi_15t_t2', 'BraTS_T2', 'ixi_15t_t2_brats_t2', gt_tumor),
        ('ixi_3t_15t_t2', 'BraTS_T2', 'ixi_3t_15t_t2_brats_t2', gt_tumor),
        ('mood_ixi_3t_t1t2', 'BraTS_T2', 'mood_ixi_3t_t1t2_brats_t2', gt_tumor),

        # Baseline (all data, T1+T2) → both BraTS T1 and T2
        ('mood_ixi_all', 'BraTS_T1', 'mood_ixi_all_brats_t1', gt_tumor),
        ('mood_ixi_all', 'BraTS_T2', 'mood_ixi_all_brats_t2', gt_tumor),
    ]

    all_results = []

    for model, test, pred_folder, gt_path in evaluations:
        print(f'Evaluating {model} on {test} (FAST)...')
        r = evaluate_model(results_dir / pred_folder, gt_path)
        if r:
            r['model'] = model
            r['test'] = test
            all_results.append(r)
            print(f'  Dice: {r["dice_avg"]:.4f} +/- {r["dice_std"]:.4f} | Recall: {r["recall"]:.4f} | Precision: {r["precision"]:.4f} | N={r["n"]}')
        else:
            print(f'  SKIPPED - no predictions found')

    # Save results
    output_file = f'results/fast/evaluation_fast_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f'\nResults saved to {output_file}')

    # Summary table
    print('\n' + '='*120)
    print('FAST EVALUATION RESULTS - All 10 Jobs')
    print('='*120)
    print(f'\n{"Model":<30} {"Test":<12} {"Dice Avg":>10} {"Dice Std":>10} {"Dice Best":>10} {"Recall":>10} {"Precision":>10} {"N":>5}')
    print('-'*97)
    sorted_results = sorted(all_results, key=lambda x: x['dice_avg'], reverse=True)
    for r in sorted_results:
        print(f'{r["model"]:<30} {r["test"]:<12} {r["dice_avg"]:>10.4f} {r["dice_std"]:>10.4f} {r["dice_best"]:>10.4f} {r["recall"]:>10.4f} {r["precision"]:>10.4f} {r["n"]:>5}')


if __name__ == '__main__':
    main()
