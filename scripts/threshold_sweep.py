#!/usr/bin/env python
"""
Threshold sweep: find the best anomaly_threshold (and area_threshold) for each config.

Uses saved diff_maps + reconstructions to replay StRegA post-processing offline
(no GPU needed). Two-phase approach:
  Phase 1 (fast): Sweep anomaly_threshold with fixed area_threshold, using
                   multiprocessing across subjects.
  Phase 2 (fine): Sweep area_threshold around the best anomaly_threshold.

Post-processing pipeline (from inference.py detect_anomalies):
    1. Keep only positive differences
    2. Clamp values > anomaly_threshold to 1
    3. Otsu thresholding
    4. Morphological area opening (area_threshold)
    5. Remove detections outside brain mask (normalized_input > 0)
"""

import argparse
import numpy as np
import nibabel as nib
import h5py
from pathlib import Path
from scipy.ndimage import zoom
from skimage import morphology, filters
from datetime import datetime
import json
import sys
import multiprocessing as mp
from functools import partial
import time

GT_H5 = '/project/detectanomaly/training/h5_strega/brats_tumor_gt.h5'

CONFIGS = [
    ('mood_ixi_3t_15t', 'BraTS_T1', 'mood_ixi_3t_15t_brats_t1'),
    ('ixi_3t_15t_t2',   'BraTS_T2', 'ixi_3t_15t_t2_brats_t2'),
    ('mood_ixi_all',    'BraTS_T1', 'mood_ixi_all_brats_t1'),
    ('mood_ixi_all',    'BraTS_T2', 'mood_ixi_all_brats_t2'),
]

# Phase 1: coarse anomaly_threshold sweep (fixed area=256)
COARSE_THRESHOLDS = sorted(set(
    [0.001, 0.002, 0.005] +
    list(np.round(np.arange(0.01, 0.10, 0.005), 4)) +
    list(np.round(np.arange(0.10, 0.35, 0.01), 4)) +
    list(np.round(np.arange(0.35, 0.60, 0.025), 4)) +
    [0.60, 0.70, 0.80, 1.0]
))

AREA_THRESHOLDS = [0, 32, 64, 128, 256, 512, 1024]


def apply_postprocessing(pos_diff, brain_mask, anomaly_threshold, area_threshold):
    """
    Replay StRegA post-processing from pre-computed positive diff + brain mask.
    
    Args:
        pos_diff: (D, H, W) positive-only diff (already clipped, slices-first)
        brain_mask: (D, H, W) boolean brain mask
        anomaly_threshold: threshold for initial clamping
        area_threshold: minimum area for morphological opening
    
    Returns:
        binary mask (D, H, W)
    """
    # 2. Clamp values > anomaly_threshold to 1
    m = pos_diff.copy()
    m[m > anomaly_threshold] = 1.0

    # 3. Otsu thresholding
    if m.max() > 0:
        val = filters.threshold_otsu(m)
        thr = m > val
    else:
        thr = m > 0

    # 4. Morphological area opening (per-slice)
    if area_threshold > 0:
        final = np.zeros(thr.shape, dtype=np.float32)
        for i in range(thr.shape[0]):
            final[i] = morphology.area_opening(
                thr[i], area_threshold=area_threshold
            ).astype(np.float32)
    else:
        final = thr.astype(np.float32)

    # 5. Brain mask
    final[~brain_mask] = 0
    return final


def compute_dice(pred, gt):
    intersection = np.sum(pred * gt)
    return float((2 * intersection) / (np.sum(pred) + np.sum(gt) + 1e-8))


def process_subject(args_tuple):
    """
    Process one subject across all thresholds. Designed for multiprocessing.
    
    Args:
        args_tuple: (subj_id, diff_path, recon_path, gt_path_info, thresholds, area_threshold)
    
    Returns:
        dict mapping threshold -> dice score
    """
    subj_id, diff_path, recon_path, gt_h5_path, thresholds, area_threshold = args_tuple
    
    # Load data
    diff_map = nib.load(str(diff_path)).get_fdata().astype(np.float32)
    recon = nib.load(str(recon_path)).get_fdata().astype(np.float32)
    
    with h5py.File(gt_h5_path, 'r') as gt_h5:
        gt = gt_h5[subj_id][:].astype(np.float32)
    
    # Resize GT to match pred if needed  
    if diff_map.shape != gt.shape:
        scale = [diff_map.shape[i] / gt.shape[i] for i in range(3)]
        gt = zoom(gt, scale, order=0)
    
    gt_bin = (gt > 0).astype(np.float32)
    
    # Pre-compute invariants (slices-first for per-slice morphology)
    dm = np.moveaxis(diff_map, 2, 0)   # (D, H, W)
    recon_s = np.moveaxis(recon, 2, 0)
    norm_input = recon_s - dm
    brain_mask = norm_input > 0
    
    # Positive diff (step 1 — shared across all thresholds)
    pos_diff = dm.copy()
    pos_diff[pos_diff < 0] = 0
    
    gt_s = np.moveaxis(gt_bin, 2, 0)  # (D, H, W)
    
    results = {}
    for at in thresholds:
        mask = apply_postprocessing(pos_diff, brain_mask, at, area_threshold)
        results[at] = compute_dice(mask, gt_s)
    
    return subj_id, results


def process_subject_area_sweep(args_tuple):
    """Process one subject across area thresholds at a fixed anomaly threshold."""
    subj_id, diff_path, recon_path, gt_h5_path, anomaly_threshold, area_thresholds = args_tuple
    
    diff_map = nib.load(str(diff_path)).get_fdata().astype(np.float32)
    recon = nib.load(str(recon_path)).get_fdata().astype(np.float32)
    
    with h5py.File(gt_h5_path, 'r') as gt_h5:
        gt = gt_h5[subj_id][:].astype(np.float32)
    
    if diff_map.shape != gt.shape:
        scale = [diff_map.shape[i] / gt.shape[i] for i in range(3)]
        gt = zoom(gt, scale, order=0)
    
    gt_bin = (gt > 0).astype(np.float32)
    
    dm = np.moveaxis(diff_map, 2, 0)
    recon_s = np.moveaxis(recon, 2, 0)
    norm_input = recon_s - dm
    brain_mask = norm_input > 0
    pos_diff = dm.copy()
    pos_diff[pos_diff < 0] = 0
    gt_s = np.moveaxis(gt_bin, 2, 0)
    
    results = {}
    for area in area_thresholds:
        mask = apply_postprocessing(pos_diff, brain_mask, anomaly_threshold, area)
        results[area] = compute_dice(mask, gt_s)
    
    return subj_id, results


def sweep_config(pred_dir, thresholds, area_threshold, max_subjects=None, n_workers=8):
    """Phase 1: sweep anomaly_threshold at fixed area_threshold."""
    pred_dir = Path(pred_dir)
    diff_files = sorted(pred_dir.glob('*_diff_map.nii.gz'))
    
    if len(diff_files) == 0:
        print("  No diff_map files found!")
        return {}

    with h5py.File(GT_H5, 'r') as f:
        gt_keys = set(k for k in f.keys() if k.isdigit())
    
    subjects = []
    for df in diff_files:
        subj_id = df.name.split('_')[0]
        rf = pred_dir / f"{subj_id}_reconstruction.nii.gz"
        if subj_id in gt_keys and rf.exists():
            subjects.append((subj_id, str(df), str(rf), GT_H5, thresholds, area_threshold))
    
    if max_subjects:
        subjects = subjects[:max_subjects]
    
    n = len(subjects)
    print(f"  Processing {n} subjects with {n_workers} workers...")
    t0 = time.time()
    
    with mp.Pool(n_workers) as pool:
        results_list = []
        for i, result in enumerate(pool.imap_unordered(process_subject, subjects)):
            results_list.append(result)
            if (i + 1) % 50 == 0 or (i + 1) == n:
                elapsed = time.time() - t0
                eta = elapsed / (i + 1) * (n - i - 1)
                print(f"    {i+1}/{n} done ({elapsed:.0f}s elapsed, ~{eta:.0f}s remaining)")
    
    # Aggregate
    all_dice = {at: [] for at in thresholds}
    for subj_id, subj_results in results_list:
        for at, dice in subj_results.items():
            all_dice[at].append(dice)
    
    return all_dice


def sweep_area(pred_dir, best_at, area_thresholds, max_subjects=None, n_workers=8):
    """Phase 2: sweep area_threshold at the best anomaly_threshold."""
    pred_dir = Path(pred_dir)
    diff_files = sorted(pred_dir.glob('*_diff_map.nii.gz'))

    with h5py.File(GT_H5, 'r') as f:
        gt_keys = set(k for k in f.keys() if k.isdigit())
    
    subjects = []
    for df in diff_files:
        subj_id = df.name.split('_')[0]
        rf = pred_dir / f"{subj_id}_reconstruction.nii.gz"
        if subj_id in gt_keys and rf.exists():
            subjects.append((subj_id, str(df), str(rf), GT_H5, best_at, area_thresholds))
    
    if max_subjects:
        subjects = subjects[:max_subjects]
    
    n = len(subjects)
    print(f"  Area sweep: {n} subjects, {len(area_thresholds)} area values, at={best_at:.4f}")
    t0 = time.time()
    
    with mp.Pool(n_workers) as pool:
        results_list = list(pool.imap_unordered(process_subject_area_sweep, subjects))
    
    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.0f}s")
    
    all_dice = {area: [] for area in area_thresholds}
    for subj_id, subj_results in results_list:
        for area, dice in subj_results.items():
            all_dice[area].append(dice)
    
    return all_dice


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_dir', default='results/fast',
                        help='Base directory containing diff_maps')
    parser.add_argument('--max_subjects', type=int, default=None,
                        help='Limit number of subjects for faster testing')
    parser.add_argument('--config_index', type=int, default=None,
                        help='Run only one config (0-3) for parallelism')
    parser.add_argument('--workers', type=int, default=8,
                        help='Number of parallel workers')
    parser.add_argument('--phase1_area', type=int, default=256,
                        help='Fixed area_threshold for phase 1 (coarse AT sweep)')
    args = parser.parse_args()
    
    results_base = Path(args.results_dir)
    
    configs = CONFIGS
    if args.config_index is not None:
        configs = [CONFIGS[args.config_index]]
    
    all_results = {}
    
    for model, test_set, pred_folder in configs:
        pred_dir = results_base / pred_folder
        config_key = f"{model}_{test_set}"
        print(f"\n{'='*70}")
        print(f"Config: {config_key}")
        print(f"  Dir: {pred_dir}")
        
        # ==== PHASE 1: Sweep anomaly_threshold at fixed area ====
        print(f"\n  PHASE 1: Sweep {len(COARSE_THRESHOLDS)} anomaly thresholds (area={args.phase1_area})")
        dice_by_at = sweep_config(pred_dir, COARSE_THRESHOLDS, args.phase1_area, 
                                   args.max_subjects, args.workers)
        
        if not dice_by_at:
            continue
        
        # Print phase 1 results
        print(f"\n  {'AT':>8} {'Dice mean':>10} {'Dice std':>10} {'Dice med':>10} {'N':>5}")
        print(f"  {'-'*48}")
        
        best_at = None
        best_dice = -1
        for at in COARSE_THRESHOLDS:
            scores = dice_by_at[at]
            if len(scores) == 0:
                continue
            m = np.mean(scores)
            s = np.std(scores)
            md = np.median(scores)
            marker = ""
            if m > best_dice:
                best_dice = m
                best_at = at
                marker = " ***"
            print(f"  {at:8.4f} {m:10.4f} {s:10.4f} {md:10.4f} {len(scores):5d}{marker}")
        
        print(f"\n  Phase 1 best: at={best_at:.4f}, Dice={best_dice:.4f} (area={args.phase1_area})")
        
        # ==== PHASE 2: Sweep area_threshold at best AT ====
        print(f"\n  PHASE 2: Sweep area_threshold at at={best_at:.4f}")
        dice_by_area = sweep_area(pred_dir, best_at, AREA_THRESHOLDS,
                                   args.max_subjects, args.workers)
        
        best_area = None
        best_area_dice = -1
        print(f"\n  {'Area':>6} {'Dice mean':>10} {'Dice std':>10} {'Dice med':>10}")
        print(f"  {'-'*40}")
        for area in AREA_THRESHOLDS:
            scores = dice_by_area[area]
            if len(scores) == 0:
                continue
            m = np.mean(scores)
            s = np.std(scores)
            md = np.median(scores)
            marker = ""
            if m > best_area_dice:
                best_area_dice = m
                best_area = area
                marker = " ***"
            print(f"  {area:6d} {m:10.4f} {s:10.4f} {md:10.4f}{marker}")
        
        print(f"\n  ** BEST: at={best_at:.4f}, area={best_area}, Dice={best_area_dice:.4f}")
        
        # Store results
        config_results = {
            'phase1': {},
            'phase2': {},
            'best': {
                'anomaly_threshold': float(best_at),
                'area_threshold': int(best_area),
                'dice_mean': float(best_area_dice),
            }
        }
        for at in COARSE_THRESHOLDS:
            scores = dice_by_at[at]
            if scores:
                config_results['phase1'][f'{at:.4f}'] = {
                    'dice_mean': float(np.mean(scores)),
                    'dice_std': float(np.std(scores)),
                    'dice_median': float(np.median(scores)),
                    'n': len(scores),
                }
        for area in AREA_THRESHOLDS:
            scores = dice_by_area[area]
            if scores:
                config_results['phase2'][str(area)] = {
                    'dice_mean': float(np.mean(scores)),
                    'dice_std': float(np.std(scores)),
                    'dice_median': float(np.median(scores)),
                    'n': len(scores),
                }
        all_results[config_key] = config_results
    
    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY: Best thresholds per config")
    print(f"{'Config':<30} {'Best AT':>8} {'Best Area':>10} {'Best Dice':>10}")
    print(f"{'-'*62}")
    for config_key, cr in all_results.items():
        b = cr['best']
        print(f"{config_key:<30} {b['anomaly_threshold']:8.4f} {b['area_threshold']:10d} {b['dice_mean']:10.4f}")
    
    # Save
    out_path = results_base / f'threshold_sweep_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    with open(out_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nFull results saved to: {out_path}")


if __name__ == '__main__':
    main()
