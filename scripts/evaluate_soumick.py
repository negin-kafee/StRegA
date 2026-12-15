#!/usr/bin/env python
"""
Evaluation script using Soumick's methodology:

1. Threshold sweep (downsampled 4x) to find optimal global Dice threshold
2. Per-slice & per-volume Dice at optimal threshold
3. Slice-level detection AUROC (score = mean recon error per slice)
4. Size-stratified Dice and detection AUROC (one-vs-rest)

Size groups (per-slice GT pixels in prediction space, 256x256):
  Boundaries are Q1/Q3 of tumor pixel counts across all 23,007 tumor-bearing
  slices (346 BraTS subjects, GT resized from 240x240 to 256x256 with order=0).
  Small  : <= 563 px   (Q1, 25th percentile → ~25% of tumor slices)
  Medium : 563 - 2585 px (IQR → ~50% of tumor slices)
  Large  : > 2585 px   (Q3, 75th percentile → ~25% of tumor slices)

Size-stratified AUROC: positives = tumor slices in that group,
                        negatives = ALL non-tumor slices (shared).

Usage:
  python scripts/evaluate_soumick.py --workers 8
"""

import os
os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

import numpy as np
import nibabel as nib
import h5py
from pathlib import Path
from scipy.ndimage import zoom
from sklearn.metrics import roc_auc_score
import csv, json, time, argparse
import multiprocessing as mp

GT_H5 = '/project/detectanomaly/training/h5_strega/brats_tumor_gt.h5'
RESULTS_BASE = Path('results/fast')
EVAL_DIR = RESULTS_BASE / 'evaluation_v3'

CONFIGS = [
    ('mood_3t',            'BraTS_T1', 'mood_3t_brats_t1'),
    ('mood_ixi_3t',        'BraTS_T1', 'mood_ixi_3t_brats_t1'),
    ('mood_ixi_3t_15t',    'BraTS_T1', 'mood_ixi_3t_15t_brats_t1'),
    ('mood_ixi_3t_t1t2',   'BraTS_T1', 'mood_ixi_3t_t1t2_brats_t1'),
    ('mood_ixi_3t_t1t2',   'BraTS_T2', 'mood_ixi_3t_t1t2_brats_t2'),
    ('mood_ixi_all',       'BraTS_T1', 'mood_ixi_all_brats_t1'),
    ('mood_ixi_all',       'BraTS_T2', 'mood_ixi_all_brats_t2'),
    ('ixi_3t_t2',          'BraTS_T2', 'ixi_3t_t2_brats_t2'),
    ('ixi_3t_15t_t2',      'BraTS_T2', 'ixi_3t_15t_t2_brats_t2'),
    ('ixi_15t_t2',         'BraTS_T2', 'ixi_15t_t2_brats_t2'),
]

THRESHOLDS = np.arange(0.01, 0.96, 0.01)  # 95 candidates (extended down to 0.01)


# ─────────────────────── Phase A: threshold sweep + detection scores ─────

def phase_a_worker(args):
    """Per-subject: downsampled threshold stats + per-slice mean scores."""
    subj_id, diff_path, gt_h5_path = args

    diff_map = nib.load(str(diff_path)).get_fdata().astype(np.float32)
    with h5py.File(gt_h5_path, 'r') as f:
        gt = f[subj_id][:].astype(np.float32)

    if diff_map.shape != gt.shape:
        scale = [diff_map.shape[i] / gt.shape[i] for i in range(3)]
        gt = zoom(gt, scale, order=0)

    anomaly = np.clip(diff_map, 0, None)
    gt_bin = (gt > 0).astype(np.float32)

    # Downsampled 4x for threshold sweep
    anomaly_ds = anomaly[::4, ::4, :].flatten()
    gt_ds = gt_bin[::4, ::4, :].flatten()

    n_thresh = len(THRESHOLDS)
    # (intersection, sum_pred, sum_gt) per threshold
    thresh_stats = np.zeros((n_thresh, 3), dtype=np.float64)
    for ti, t in enumerate(THRESHOLDS):
        pred_ds = (anomaly_ds >= t).astype(np.float32)
        thresh_stats[ti, 0] = np.sum(pred_ds * gt_ds)
        thresh_stats[ti, 1] = np.sum(pred_ds)
    thresh_stats[:, 2] = np.sum(gt_ds)  # same for all thresholds

    # Per-slice detection scores
    n_slices = anomaly.shape[2]
    slice_info = []
    for s in range(n_slices):
        gt_px = int(gt_bin[:, :, s].sum())
        mean_score = float(np.mean(anomaly[:, :, s]))
        slice_info.append((subj_id, s, mean_score, gt_px))

    return subj_id, thresh_stats, slice_info


# ─────────────────────── Phase B: Dice at optimal threshold ──────────────

def phase_b_worker(args):
    """Per-subject: per-slice + per-volume Dice at fixed threshold."""
    subj_id, diff_path, gt_h5_path, threshold = args

    diff_map = nib.load(str(diff_path)).get_fdata().astype(np.float32)
    with h5py.File(gt_h5_path, 'r') as f:
        gt = f[subj_id][:].astype(np.float32)

    if diff_map.shape != gt.shape:
        scale = [diff_map.shape[i] / gt.shape[i] for i in range(3)]
        gt = zoom(gt, scale, order=0)

    anomaly = np.clip(diff_map, 0, None)
    pred_bin = (anomaly >= threshold).astype(np.float32)
    gt_bin = (gt > 0).astype(np.float32)

    # Per-volume Dice
    inter_3d = np.sum(pred_bin * gt_bin)
    denom_3d = np.sum(pred_bin) + np.sum(gt_bin)
    vol_dice = float(2 * inter_3d / denom_3d) if denom_3d > 0 else 1.0

    # Per-slice Dice
    n_slices = pred_bin.shape[2]
    slice_rows = []
    for s in range(n_slices):
        p_s = pred_bin[:, :, s]
        g_s = gt_bin[:, :, s]
        gt_px = int(g_s.sum())
        pred_px = int(p_s.sum())
        inter_s = np.sum(p_s * g_s)
        denom_s = pred_px + gt_px
        dice_s = float(2 * inter_s / denom_s) if denom_s > 0 else 1.0
        slice_rows.append({
            'subject': subj_id,
            'slice': s,
            'dice': dice_s,
            'gt_pixels': gt_px,
            'pred_pixels': pred_px,
        })

    vol_row = {
        'subject': subj_id,
        'dice_volume': vol_dice,
        'gt_voxels': int(gt_bin.sum()),
        'pred_voxels': int(pred_bin.sum()),
    }
    return vol_row, slice_rows


# ─────────────────────── Helpers ─────────────────────────────────────────

def bootstrap_median_ci(data, n_boot=10000, ci=0.95):
    rng = np.random.default_rng(42)
    n = len(data)
    medians = np.array([np.median(data[rng.integers(0, n, size=n)])
                        for _ in range(n_boot)])
    lo = np.percentile(medians, (1 - ci) / 2 * 100)
    hi = np.percentile(medians, (1 + ci) / 2 * 100)
    return float(np.median(data)), float(lo), float(hi)


def compute_dice_stats(dices):
    d = np.array(dices, dtype=np.float64)
    q1, med, q3 = np.percentile(d, [25, 50, 75])
    result = {'median': float(med), 'q1': float(q1), 'q3': float(q3), 'n': len(d)}
    if len(d) >= 20:
        _, lo, hi = bootstrap_median_ci(d)
        result['ci_lo'] = lo
        result['ci_hi'] = hi
    return result


def size_group(gt_pixels):
    if gt_pixels <= 563:
        return 'Small'
    elif gt_pixels <= 2585:
        return 'Medium'
    else:
        return 'Large'


# ─────────────────────── Main ────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()

    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    with h5py.File(GT_H5, 'r') as f:
        gt_keys = set(k for k in f.keys() if k.isdigit())

    all_summaries = []

    for model, test_set, pred_folder in CONFIGS:
        tag = f"{model}_{test_set}"
        pred_dir = RESULTS_BASE / pred_folder

        if not pred_dir.exists():
            print(f"[skip] {tag}: {pred_dir} not found")
            continue

        diff_files = sorted(pred_dir.glob('*_diff_map.nii.gz'))
        tasks_a = []
        for df in diff_files:
            sid = df.name.split('_')[0]
            if sid in gt_keys:
                tasks_a.append((sid, str(df), GT_H5))

        n = len(tasks_a)
        print(f"\n{'='*80}")
        print(f"  {tag}  ({n} subjects)")
        print(f"{'='*80}")

        # ── Phase A: threshold sweep + detection scores ──
        print(f"  Phase A: extracting slice scores + threshold sweep data...", flush=True)
        t0 = time.time()

        global_thresh_stats = np.zeros((len(THRESHOLDS), 3), dtype=np.float64)
        all_slice_info = []  # (subject, slice, mean_score, gt_pixels)

        with mp.Pool(args.workers) as pool:
            for i, (sid, tstats, sinfo) in enumerate(
                    pool.imap_unordered(phase_a_worker, tasks_a)):
                global_thresh_stats += tstats
                all_slice_info.extend(sinfo)
                if (i + 1) % 50 == 0 or (i + 1) == n:
                    print(f"    {i+1}/{n}  ({time.time()-t0:.0f}s)", flush=True)

        # Find optimal threshold
        best_dice = 0.0
        best_thresh = THRESHOLDS[0]
        for ti, t in enumerate(THRESHOLDS):
            inter = global_thresh_stats[ti, 0]
            denom = global_thresh_stats[ti, 1] + global_thresh_stats[ti, 2]
            dice = 2 * inter / denom if denom > 0 else 0.0
            if dice > best_dice:
                best_dice = dice
                best_thresh = t

        print(f"  Optimal threshold: {best_thresh:.2f}  (global Dice on 4x ds: {best_dice:.4f})")
        print(f"  Phase A done in {time.time()-t0:.0f}s")

        # ── Detection AUROC ──
        all_scores = np.array([s[2] for s in all_slice_info])
        all_labels = np.array([1 if s[3] > 0 else 0 for s in all_slice_info])

        if len(np.unique(all_labels)) > 1:
            detection_auroc = float(roc_auc_score(all_labels, all_scores))
        else:
            detection_auroc = float('nan')

        # Build lookup: (subject, slice) → (mean_score, gt_pixels, has_tumor)
        slice_lookup = {}
        neg_scores = []
        for subj, sl, mscore, gtpx in all_slice_info:
            has = gtpx > 0
            slice_lookup[(subj, sl)] = (mscore, gtpx, has)
            if not has:
                neg_scores.append(mscore)

        # Size-stratified detection AUROC (one-vs-rest)
        size_aurocs = {}
        for grp in ['Small', 'Medium', 'Large']:
            grp_scores = []
            for subj, sl, mscore, gtpx in all_slice_info:
                if gtpx > 0 and size_group(gtpx) == grp:
                    grp_scores.append(mscore)
            combined_scores = np.array(grp_scores + neg_scores)
            combined_labels = np.array([1]*len(grp_scores) + [0]*len(neg_scores))
            if len(np.unique(combined_labels)) > 1 and len(grp_scores) > 0:
                size_aurocs[grp] = float(roc_auc_score(combined_labels, combined_scores))
            else:
                size_aurocs[grp] = float('nan')

        # ── Phase B: Dice at optimal threshold ──
        print(f"  Phase B: computing Dice at threshold={best_thresh:.2f}...", flush=True)
        t1 = time.time()

        tasks_b = [(sid, dpath, gpath, float(best_thresh))
                   for sid, dpath, gpath in tasks_a]

        all_vol_rows = []
        all_slice_rows = []

        with mp.Pool(args.workers) as pool:
            for i, (vrow, srows) in enumerate(
                    pool.imap_unordered(phase_b_worker, tasks_b)):
                all_vol_rows.append(vrow)
                all_slice_rows.extend(srows)
                if (i + 1) % 50 == 0 or (i + 1) == n:
                    print(f"    {i+1}/{n}  ({time.time()-t1:.0f}s)", flush=True)

        print(f"  Phase B done in {time.time()-t1:.0f}s")

        # ── Aggregate Dice stats ──
        # Per-volume
        vol_dices = [v['dice_volume'] for v in all_vol_rows]
        vol_dice_stats = compute_dice_stats(vol_dices)

        # Per-slice (tumor slices only)
        tumor_slice_dices = [r['dice'] for r in all_slice_rows if r['gt_pixels'] > 0]
        slice_dice_stats = compute_dice_stats(tumor_slice_dices)

        # Size-stratified Dice
        size_stats = {}
        for grp in ['Small', 'Medium', 'Large']:
            grp_dices = [r['dice'] for r in all_slice_rows
                         if r['gt_pixels'] > 0 and size_group(r['gt_pixels']) == grp]
            dice_s = compute_dice_stats(grp_dices) if grp_dices else {}
            n_slices = len(grp_dices)
            size_stats[grp] = {
                'n_slices': n_slices,
                'dice': dice_s,
                'auroc': size_aurocs[grp],
            }

        # ── Save CSVs ──
        # Per-slice CSV
        all_slice_rows.sort(key=lambda r: (r['subject'], r['slice']))
        csv_slice = EVAL_DIR / f'{pred_folder}_per_slice.csv'
        with open(csv_slice, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=[
                'subject', 'slice', 'dice', 'gt_pixels', 'pred_pixels',
                'mean_recon_error', 'has_tumor', 'size_group'])
            w.writeheader()
            for r in all_slice_rows:
                gtpx = r['gt_pixels']
                has = gtpx > 0
                info = slice_lookup.get((r['subject'], r['slice']), (0, 0, False))
                w.writerow({
                    'subject': r['subject'],
                    'slice': r['slice'],
                    'dice': f"{r['dice']:.6f}",
                    'gt_pixels': gtpx,
                    'pred_pixels': r['pred_pixels'],
                    'mean_recon_error': f"{info[0]:.6f}",
                    'has_tumor': has,
                    'size_group': size_group(gtpx) if has else 'none',
                })

        # Per-volume CSV
        all_vol_rows.sort(key=lambda r: r['subject'])
        csv_vol = EVAL_DIR / f'{pred_folder}_per_volume.csv'
        with open(csv_vol, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=[
                'subject', 'dice_volume', 'gt_voxels', 'pred_voxels'])
            w.writeheader()
            w.writerows(all_vol_rows)

        # ── Summary ──
        summary = {
            'config': tag,
            'model': model,
            'test_set': test_set,
            'n_subjects': len(all_vol_rows),
            'n_tumor_slices': len(tumor_slice_dices),
            'n_nontumor_slices': len(neg_scores),
            'optimal_threshold': float(best_thresh),
            'global_dice_4x_ds': float(best_dice),
            'vol_dice': vol_dice_stats,
            'slice_dice': slice_dice_stats,
            'detection_auroc': detection_auroc,
            'size_stats': size_stats,
        }
        all_summaries.append(summary)

        # Print
        vd = vol_dice_stats
        sd = slice_dice_stats
        print(f"\n  Results:")
        print(f"    Threshold:        {best_thresh:.2f}")
        print(f"    Vol Dice:         {vd['median']:.3f} [{vd['q1']:.3f}–{vd['q3']:.3f}]")
        print(f"    Slice Dice:       {sd['median']:.3f} [{sd['q1']:.3f}–{sd['q3']:.3f}]")
        print(f"    Detection AUROC:  {detection_auroc:.4f}")
        for grp in ['Small', 'Medium', 'Large']:
            ss = size_stats[grp]
            d = ss['dice']
            print(f"    {grp:>7} (n={ss['n_slices']:,}): "
                  f"Dice {d.get('median',0):.3f} [{d.get('q1',0):.3f}–{d.get('q3',0):.3f}]  "
                  f"AUROC {ss['auroc']:.4f}")

    # ── Save global summary ──
    with open(EVAL_DIR / 'summary_v3.json', 'w') as f:
        json.dump(all_summaries, f, indent=2, default=str)
    print(f"\n{'='*80}")
    print(f"All done. Saved → {EVAL_DIR / 'summary_v3.json'}")
    print(f"{'='*80}")


if __name__ == '__main__':
    main()
