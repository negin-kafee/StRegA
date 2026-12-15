#!/usr/bin/env python
"""
Post-hoc metrics computation from raw predictions saved by inference scripts.

Loads per-subject .npz files from raw_predictions/ and computes:
  1. Per-slice Dice  (median +/- IQR, median with 95% CI)  [tumour slices only]
  2. Per-volume Dice (median +/- IQR, median with 95% CI)  [tumour-bearing subjects only]
  3. Slice-wise AUROC (detection: tumour vs no-tumour)
  4. Size-stratified Dice and AUROC (small / medium / large)

Tumour-size bins (GT pixel count per 256x256 slice):
  Small  : <= 494 pixels
  Medium : 494 - 2 270 pixels
  Large  : > 2 270 pixels

Size-stratified AUROC note
--------------------------
  For each size group, positives are the tumour slices in that group and
  negatives are ALL non-tumour slices (shared across groups).  This is a
  one-vs-rest design; the three stratified AUROCs therefore do NOT partition
  the overall AUROC.

Outputs
-------
  slice_scores.csv        - subject_id, slice_id, dice_score, reconstruction_error,
                            tumor_pixels, size_group, has_tumor, slice_prediction
  slice_predictions.csv   - subject_id, slice_id, prediction
  metrics_summary.csv     - all aggregate metrics in one row
  (stdout)                - human-readable report

Usage
-----
  python compute_metrics.py --raw_dir /path/to/raw_predictions [--threshold 0.35]
"""

import os
import argparse
import csv
import numpy as np
from sklearn.metrics import roc_auc_score


# ---------------------------------------------------------------- helpers --

def dice_coefficient(pred_binary, gt_binary):
    """Dice between two binary arrays (any shape).

    Returns 1.0 when both prediction and ground truth are empty (true negative).
    Returns 0.0 when only one of them is empty.
    """
    intersection = np.sum(pred_binary * gt_binary)
    sum_pred = np.sum(pred_binary)
    sum_gt = np.sum(gt_binary)
    total = sum_pred + sum_gt
    if total == 0:
        # Both empty: true negative, perfect agreement.
        return 1.0
    return 2.0 * intersection / total


def bootstrap_median_ci(values, n_boot=10000, ci=0.95, seed=42):
    """Bootstrap 95 % confidence interval for the median."""
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    medians = np.empty(n_boot)
    n = len(values)
    for i in range(n_boot):
        medians[i] = np.median(values[rng.integers(0, n, size=n)])
    alpha = (1.0 - ci) / 2.0
    return float(np.percentile(medians, alpha * 100)), float(
        np.percentile(medians, (1 - alpha) * 100))


def median_iqr(values):
    """Return (median, Q1, Q3)."""
    values = np.asarray(values, dtype=np.float64)
    q1, med, q3 = np.percentile(values, [25, 50, 75])
    return float(med), float(q1), float(q3)


def find_optimal_threshold(raw_dir, npz_files):
    """Sweep thresholds on down-sampled pixels to maximise Dice."""
    all_preds, all_gts = [], []
    for f in npz_files:
        data = np.load(os.path.join(raw_dir, f))
        for i in range(len(data['slice_ids'])):
            pred_ds = data['anomaly_maps'][i][::4, ::4].astype(
                np.float32).flatten()
            gt_ds = (data['gt_masks'][i][::4, ::4] > 0).astype(
                np.float32).flatten()
            all_preds.append(pred_ds)
            all_gts.append(gt_ds)
    all_preds = np.concatenate(all_preds)
    all_gts = np.concatenate(all_gts)

    best_thresh, best_dice = 0.5, 0.0
    for t in np.arange(0.05, 0.95, 0.01):
        d = dice_coefficient((all_preds >= t).astype(np.float32), all_gts)
        if d > best_dice:
            best_dice, best_thresh = d, t
    return float(best_thresh), float(best_dice)


def size_group(tumor_pixels):
    if tumor_pixels <= 494:
        return 'small'
    elif tumor_pixels <= 2270:
        return 'medium'
    else:
        return 'large'


def fmt_iqr(med, q1, q3):
    return f"{med:.4f} [{q1:.4f} - {q3:.4f}]"


def fmt_ci(med, lo, hi):
    return f"{med:.4f} (95 % CI {lo:.4f} - {hi:.4f})"


# ------------------------------------------------------------------ main --

def main():
    parser = argparse.ArgumentParser(
        description='Post-hoc metrics from saved raw predictions')
    parser.add_argument('--raw_dir', type=str, required=True,
                        help='Directory with per-subject .npz files')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory (default: parent of raw_dir)')
    parser.add_argument('--threshold', type=float, default=None,
                        help='Fixed binarisation threshold; if omitted, '
                             'the optimal threshold is found automatically')
    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = os.path.dirname(os.path.normpath(args.raw_dir))
    os.makedirs(args.output_dir, exist_ok=True)

    npz_files = sorted(
        [f for f in os.listdir(args.raw_dir) if f.endswith('.npz')])
    if not npz_files:
        print(f"No .npz files found in {args.raw_dir}")
        return
    print(f"Found {len(npz_files)} subject files in {args.raw_dir}")

    # -- 1. decide threshold ------------------------------------------------
    if args.threshold is not None:
        threshold = args.threshold
        print(f"Using provided threshold: {threshold:.4f}")
    else:
        print("Finding optimal threshold (this may take a minute) ...")
        threshold, global_dice = find_optimal_threshold(
            args.raw_dir, npz_files)
        print(f"Optimal threshold: {threshold:.4f}  "
              f"(global Dice {global_dice:.4f})")

    # -- 2. compute per-slice + per-volume metrics --------------------------
    slice_rows = []               # per-slice records
    volume_dice_scores = []       # one Dice per tumour-bearing subject
    subject_has_tumour = []       # track which subjects contain tumour

    # accumulators for slice-level AUROC
    slice_scores_for_auroc = []
    slice_labels_for_auroc = []

    for npz_file in npz_files:
        subject_id = npz_file.replace('.npz', '')
        data = np.load(os.path.join(args.raw_dir, npz_file))
        anomaly_maps = data['anomaly_maps'].astype(np.float32)   # (N, H, W)
        gt_masks = data['gt_masks']                               # (N, H, W)
        slice_ids = data['slice_ids']

        # volume-level masks
        vol_pred = (anomaly_maps >= threshold).astype(np.float32)
        vol_gt = (gt_masks > 0).astype(np.float32)
        vol_dice = dice_coefficient(vol_pred, vol_gt)

        subject_tumour = bool(np.any(vol_gt > 0))
        subject_has_tumour.append(subject_tumour)

        # Only include tumour-bearing subjects in volume Dice
        if subject_tumour:
            volume_dice_scores.append(vol_dice)

        for i in range(len(slice_ids)):
            amap = anomaly_maps[i]
            gt = (gt_masks[i] > 0).astype(np.float32)
            pred_bin = (amap >= threshold).astype(np.float32)

            s_dice = dice_coefficient(pred_bin, gt)
            tumor_px = int(np.sum(gt))
            # Use mean anomaly as the slice-level detection score.
            recon_err = float(np.mean(amap))
            has_tumor = tumor_px > 0

            # Slice-level detection prediction: does the binarised
            # segmentation contain any positive pixel?
            slice_pred = 1 if np.any(pred_bin > 0) else 0

            slice_rows.append({
                'subject_id': subject_id,
                'slice_id': int(slice_ids[i]),
                'dice_score': s_dice,
                'reconstruction_error': recon_err,
                'tumor_pixels': tumor_px,
                'size_group': size_group(tumor_px) if has_tumor else 'none',
                'has_tumor': has_tumor,
                'slice_prediction': slice_pred,
            })

            slice_scores_for_auroc.append(recon_err)
            slice_labels_for_auroc.append(1 if has_tumor else 0)

    # -- 3. aggregate -------------------------------------------------------
    # --- per-slice Dice (tumour slices only) ---
    tumor_dices = [r['dice_score'] for r in slice_rows if r['has_tumor']]
    if len(tumor_dices) >= 2:
        ts_med, ts_q1, ts_q3 = median_iqr(tumor_dices)
        ts_ci_lo, ts_ci_hi = bootstrap_median_ci(tumor_dices)
    elif len(tumor_dices) == 1:
        ts_med = ts_q1 = ts_q3 = tumor_dices[0]
        ts_ci_lo = ts_ci_hi = tumor_dices[0]
    else:
        ts_med = ts_q1 = ts_q3 = ts_ci_lo = ts_ci_hi = float('nan')

    # --- per-volume Dice (tumour-bearing subjects only) ---
    if len(volume_dice_scores) >= 2:
        vd_med, vd_q1, vd_q3 = median_iqr(volume_dice_scores)
        vd_ci_lo, vd_ci_hi = bootstrap_median_ci(volume_dice_scores)
    elif len(volume_dice_scores) == 1:
        vd_med = vd_q1 = vd_q3 = volume_dice_scores[0]
        vd_ci_lo = vd_ci_hi = volume_dice_scores[0]
    else:
        vd_med = vd_q1 = vd_q3 = vd_ci_lo = vd_ci_hi = float('nan')

    # --- slice-wise AUROC ---
    labels_arr = np.array(slice_labels_for_auroc)
    scores_arr = np.array(slice_scores_for_auroc)
    if len(np.unique(labels_arr)) > 1:
        slice_auroc = roc_auc_score(labels_arr, scores_arr)
    else:
        slice_auroc = float('nan')

    # --- size-stratified metrics ---
    # Negatives shared across all groups: all non-tumour slices
    neg_scores = [r['reconstruction_error'] for r in slice_rows
                  if not r['has_tumor']]

    size_metrics = {}
    for grp in ('small', 'medium', 'large'):
        grp_dices = [r['dice_score'] for r in slice_rows
                     if r['has_tumor'] and r['size_group'] == grp]
        grp_scores = [r['reconstruction_error'] for r in slice_rows
                      if r['has_tumor'] and r['size_group'] == grp]

        if len(grp_dices) >= 2:
            g_med, g_q1, g_q3 = median_iqr(grp_dices)
            g_ci_lo, g_ci_hi = bootstrap_median_ci(grp_dices)
        elif len(grp_dices) == 1:
            g_med = g_q1 = g_q3 = grp_dices[0]
            g_ci_lo = g_ci_hi = grp_dices[0]
        else:
            g_med = g_q1 = g_q3 = g_ci_lo = g_ci_hi = float('nan')

        # AUROC: positives = slices in this size group,
        #         negatives = ALL non-tumour slices (one-vs-rest design)
        combined_scores = np.array(grp_scores + neg_scores)
        combined_labels = np.array(
            [1] * len(grp_scores) + [0] * len(neg_scores))
        if len(np.unique(combined_labels)) > 1 and len(grp_scores) > 0:
            grp_auroc = roc_auc_score(combined_labels, combined_scores)
        else:
            grp_auroc = float('nan')

        size_metrics[grp] = {
            'n': len(grp_dices),
            'median': g_med, 'q1': g_q1, 'q3': g_q3,
            'ci_lo': g_ci_lo, 'ci_hi': g_ci_hi,
            'auroc': grp_auroc,
        }

    # -- 4. write CSVs ------------------------------------------------------
    # slice_scores.csv
    scores_path = os.path.join(args.output_dir, 'slice_scores.csv')
    score_fields = [
        'subject_id', 'slice_id', 'dice_score',
        'reconstruction_error', 'tumor_pixels', 'size_group',
        'has_tumor', 'slice_prediction',
    ]
    with open(scores_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=score_fields)
        w.writeheader()
        for r in slice_rows:
            w.writerow({k: r[k] for k in score_fields})

    # slice_predictions.csv
    preds_path = os.path.join(args.output_dir, 'slice_predictions.csv')
    with open(preds_path, 'w', newline='') as f:
        w = csv.DictWriter(
            f, fieldnames=['subject_id', 'slice_id', 'prediction'])
        w.writeheader()
        for r in slice_rows:
            w.writerow({'subject_id': r['subject_id'],
                        'slice_id': r['slice_id'],
                        'prediction': r['slice_prediction']})

    # metrics_summary.csv  (one-row table for easy import)
    summary_path = os.path.join(args.output_dir, 'metrics_summary.csv')
    n_tumour_subjects = sum(subject_has_tumour)
    summary = {
        'threshold': f"{threshold:.4f}",
        'n_subjects': len(npz_files),
        'n_subjects_with_tumour': n_tumour_subjects,
        'n_slices_total': len(slice_rows),
        'n_slices_tumor': len(tumor_dices),
        # per-slice Dice
        'slice_dice_median': f"{ts_med:.4f}",
        'slice_dice_q1': f"{ts_q1:.4f}",
        'slice_dice_q3': f"{ts_q3:.4f}",
        'slice_dice_ci_lo': f"{ts_ci_lo:.4f}",
        'slice_dice_ci_hi': f"{ts_ci_hi:.4f}",
        # per-volume Dice
        'volume_dice_median': f"{vd_med:.4f}",
        'volume_dice_q1': f"{vd_q1:.4f}",
        'volume_dice_q3': f"{vd_q3:.4f}",
        'volume_dice_ci_lo': f"{vd_ci_lo:.4f}",
        'volume_dice_ci_hi': f"{vd_ci_hi:.4f}",
        # slice-wise AUROC
        'slice_auroc': f"{slice_auroc:.4f}",
    }
    for grp in ('small', 'medium', 'large'):
        m = size_metrics[grp]
        summary[f'dice_{grp}_n'] = m['n']
        summary[f'dice_{grp}_median'] = f"{m['median']:.4f}"
        summary[f'dice_{grp}_q1'] = f"{m['q1']:.4f}"
        summary[f'dice_{grp}_q3'] = f"{m['q3']:.4f}"
        summary[f'dice_{grp}_ci_lo'] = f"{m['ci_lo']:.4f}"
        summary[f'dice_{grp}_ci_hi'] = f"{m['ci_hi']:.4f}"
        summary[f'auroc_{grp}'] = f"{m['auroc']:.4f}"

    with open(summary_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary.keys()))
        w.writeheader()
        w.writerow(summary)

    # -- 5. print report ----------------------------------------------------
    print()
    print("=" * 70)
    print(f"  Threshold               : {threshold:.4f}")
    print(f"  Subjects (total)        : {len(npz_files)}")
    print(f"  Subjects (with tumour)  : {n_tumour_subjects}")
    print(f"  Total slices            : {len(slice_rows)}")
    print(f"  Tumour slices           : {len(tumor_dices)}")
    print("=" * 70)
    print()
    print("Per-slice Dice (tumour slices only)")
    print(f"  Median +/- IQR          : {fmt_iqr(ts_med, ts_q1, ts_q3)}")
    print(f"  Median (95 % CI)        : {fmt_ci(ts_med, ts_ci_lo, ts_ci_hi)}")
    print()
    print("Per-volume Dice (tumour-bearing subjects only)")
    print(f"  Median +/- IQR          : {fmt_iqr(vd_med, vd_q1, vd_q3)}")
    print(f"  Median (95 % CI)        : {fmt_ci(vd_med, vd_ci_lo, vd_ci_hi)}")
    print()
    print(f"Slice-wise AUROC          : {slice_auroc:.4f}")
    print()
    print("Size-stratified (tumour slices)")
    print(f"  {'Group':<8} {'n':>6}  "
          f"{'Dice median +/- IQR':<34} "
          f"{'Dice median (95% CI)':<38} {'AUROC'}")
    print("  " + "-" * 108)
    for grp in ('small', 'medium', 'large'):
        m = size_metrics[grp]
        dice_iqr = fmt_iqr(m['median'], m['q1'], m['q3'])
        dice_ci = fmt_ci(m['median'], m['ci_lo'], m['ci_hi'])
        print(f"  {grp:<8} {m['n']:>6}  "
              f"{dice_iqr:<34} {dice_ci:<38} {m['auroc']:.4f}")
    print()
    print(f"Saved: {scores_path}")
    print(f"       {preds_path}")
    print(f"       {summary_path}")


if __name__ == '__main__':
    main()
