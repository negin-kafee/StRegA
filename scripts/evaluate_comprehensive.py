#!/usr/bin/env python
"""
Comprehensive evaluation — two phases:

Phase 1: Extract per-slice & per-volume raw metrics from saved NIfTI predictions.
         Saves enriched CSVs with gt_pixels, pred_pixels, per-slice AUROC.
         Skips configs whose CSVs already exist (use --force to overwrite).

Phase 2: Read CSVs post-hoc. Compute summary table with:
         - Median ± IQR  and  Median [95% CI]
         - Per-slice Dice, per-volume Dice, per-slice AUROC
         - Stratified by tumor size: Small (≤494 px), Medium (494–2270), Large (>2270)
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
EVAL_DIR = RESULTS_BASE / 'evaluation_v2'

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

# Tumor size groups (per-slice, based on GT pixels in 240x240 space)
SIZE_BOUNDS = {'Small': (0, 494), 'Medium': (494, 2270), 'Large': (2270, np.inf)}


# ─────────────────────────────── Phase 1 ────────────────────────────────

def process_subject(args):
    """Extract per-slice and per-volume metrics for one subject."""
    subj_id, mask_path, diff_path, gt_h5_path = args

    pred_mask = nib.load(str(mask_path)).get_fdata().astype(np.float32)
    diff_map = nib.load(str(diff_path)).get_fdata().astype(np.float32)

    with h5py.File(gt_h5_path, 'r') as f:
        gt = f[subj_id][:].astype(np.float32)

    # Resize GT (240→256) with nearest neighbour
    if pred_mask.shape != gt.shape:
        scale = [pred_mask.shape[i] / gt.shape[i] for i in range(3)]
        gt = zoom(gt, scale, order=0)

    pred_bin = (pred_mask > 0.5).astype(np.float32)
    gt_bin = (gt > 0).astype(np.float32)

    # ── Per-volume Dice ──
    inter_3d = np.sum(pred_bin * gt_bin)
    denom_3d = np.sum(pred_bin) + np.sum(gt_bin)
    vol_dice = float((2 * inter_3d) / (denom_3d + 1e-8)) if denom_3d > 0 else 1.0

    # ── Per-slice metrics ──
    anomaly_score = np.clip(diff_map, 0, None)  # positive diff as anomaly score
    n_slices = pred_bin.shape[2]
    slice_rows = []

    for s in range(n_slices):
        p_s = pred_bin[:, :, s]
        g_s = gt_bin[:, :, s]
        a_s = anomaly_score[:, :, s]

        gt_px = int(g_s.sum())
        pred_px = int(p_s.sum())

        # Dice
        inter_s = np.sum(p_s * g_s)
        denom_s = pred_px + gt_px
        if denom_s == 0:
            dice_s = 1.0  # both empty
        else:
            dice_s = float((2 * inter_s) / (denom_s + 1e-8))

        # Slice AUROC (only if both classes present)
        if gt_px > 0 and gt_px < g_s.size:
            try:
                auroc_s = float(roc_auc_score(g_s.ravel(), a_s.ravel()))
            except ValueError:
                auroc_s = float('nan')
        else:
            auroc_s = float('nan')

        slice_rows.append({
            'subject': subj_id,
            'slice': s,
            'dice': dice_s,
            'auroc': auroc_s,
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


def run_phase1(configs, n_workers, force):
    """Extract raw metrics from NIfTI files → save CSVs."""
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    with h5py.File(GT_H5, 'r') as f:
        gt_keys = set(k for k in f.keys() if k.isdigit())

    for model, test_set, pred_folder in configs:
        tag = f"{model}_{test_set}"
        pred_dir = RESULTS_BASE / pred_folder
        csv_slice = EVAL_DIR / f'{pred_folder}_per_slice.csv'
        csv_vol = EVAL_DIR / f'{pred_folder}_per_volume.csv'

        if csv_slice.exists() and csv_vol.exists() and not force:
            print(f"[Phase1] {tag}: CSVs exist, skipping (use --force to overwrite)", flush=True)
            continue

        if not pred_dir.exists():
            print(f"[Phase1] {tag}: {pred_dir} not found, skipping", flush=True)
            continue

        mask_files = sorted(pred_dir.glob('*_anomaly_mask.nii.gz'))
        tasks = []
        for mf in mask_files:
            sid = mf.name.split('_')[0]
            diff_path = pred_dir / f"{sid}_diff_map.nii.gz"
            if sid in gt_keys and diff_path.exists():
                tasks.append((sid, str(mf), str(diff_path), GT_H5))

        n = len(tasks)
        print(f"[Phase1] {tag}: {n} subjects, {n_workers} workers...", flush=True)
        t0 = time.time()

        all_vol_rows, all_slice_rows = [], []
        with mp.Pool(n_workers) as pool:
            for i, (vol_row, slice_rows) in enumerate(
                    pool.imap_unordered(process_subject, tasks)):
                all_vol_rows.append(vol_row)
                all_slice_rows.extend(slice_rows)
                if (i + 1) % 50 == 0 or (i + 1) == n:
                    elapsed = time.time() - t0
                    eta = elapsed / (i + 1) * (n - i - 1)
                    print(f"    {i+1}/{n}  ({elapsed:.0f}s, ~{eta:.0f}s left)", flush=True)

        # Sort
        all_vol_rows.sort(key=lambda r: r['subject'])
        all_slice_rows.sort(key=lambda r: (r['subject'], r['slice']))

        # Write per-volume CSV
        with open(csv_vol, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['subject', 'dice_volume', 'gt_voxels', 'pred_voxels'])
            w.writeheader()
            w.writerows(all_vol_rows)

        # Write per-slice CSV
        with open(csv_slice, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['subject', 'slice', 'dice', 'auroc', 'gt_pixels', 'pred_pixels'])
            w.writeheader()
            for row in all_slice_rows:
                row_out = dict(row)
                if np.isnan(row_out['auroc']):
                    row_out['auroc'] = ''
                w.writerow(row_out)

        print(f"  Done in {time.time() - t0:.0f}s  → {csv_slice.name}, {csv_vol.name}", flush=True)


# ─────────────────────────────── Phase 2 ────────────────────────────────

def bootstrap_median_ci(data, n_boot=5000, ci=0.95):
    """Bootstrap 95% CI for the median."""
    rng = np.random.default_rng(42)
    medians = np.array([np.median(rng.choice(data, size=len(data), replace=True))
                        for _ in range(n_boot)])
    lo = np.percentile(medians, (1 - ci) / 2 * 100)
    hi = np.percentile(medians, (1 + ci) / 2 * 100)
    return float(np.median(data)), float(lo), float(hi)


def fmt_iqr(data):
    """Median ± IQR string."""
    q1, med, q3 = np.percentile(data, [25, 50, 75])
    return f"{med:.4f} [{q1:.4f}–{q3:.4f}]"


def fmt_ci(data):
    """Median [95% CI] string."""
    med, lo, hi = bootstrap_median_ci(data)
    return f"{med:.4f} [{lo:.4f}–{hi:.4f}]"


def load_slice_csv(path):
    """Load per-slice CSV → list of dicts with numeric types."""
    rows = []
    with open(path, 'r') as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append({
                'subject': r['subject'],
                'slice': int(r['slice']),
                'dice': float(r['dice']),
                'auroc': float(r['auroc']) if r['auroc'] not in ('', 'nan', 'NaN') else np.nan,
                'gt_pixels': int(r['gt_pixels']),
                'pred_pixels': int(r['pred_pixels']),
            })
    return rows


def load_vol_csv(path):
    rows = []
    with open(path, 'r') as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append({
                'subject': r['subject'],
                'dice_volume': float(r['dice_volume']),
                'gt_voxels': int(r['gt_voxels']),
                'pred_voxels': int(r['pred_voxels']),
            })
    return rows


def compute_stats_for_group(dices, aurocs):
    """Compute median ± IQR and median [95% CI] for a group of values."""
    result = {}
    if len(dices) > 0:
        d = np.array(dices)
        q1, med, q3 = np.percentile(d, [25, 50, 75])
        result['dice_median'] = med
        result['dice_q1'] = q1
        result['dice_q3'] = q3
        result['dice_n'] = len(d)
        if len(d) >= 20:
            _, lo, hi = bootstrap_median_ci(d)
            result['dice_ci_lo'] = lo
            result['dice_ci_hi'] = hi
    if len(aurocs) > 0:
        a = np.array(aurocs)
        q1, med, q3 = np.percentile(a, [25, 50, 75])
        result['auroc_median'] = med
        result['auroc_q1'] = q1
        result['auroc_q3'] = q3
        result['auroc_n'] = len(a)
        if len(a) >= 20:
            _, lo, hi = bootstrap_median_ci(a)
            result['auroc_ci_lo'] = lo
            result['auroc_ci_hi'] = hi
    return result


def run_phase2(configs):
    """Read CSVs and compute summary statistics."""
    print(f"\n{'='*140}")
    print("PHASE 2 — Summary Statistics from saved CSVs")
    print(f"{'='*140}\n")

    all_summaries = []

    for model, test_set, pred_folder in configs:
        tag = f"{model}_{test_set}"
        csv_slice = EVAL_DIR / f'{pred_folder}_per_slice.csv'
        csv_vol = EVAL_DIR / f'{pred_folder}_per_volume.csv'

        if not csv_slice.exists() or not csv_vol.exists():
            print(f"  {tag}: CSVs not found, skipping")
            continue

        slices = load_slice_csv(csv_slice)
        vols = load_vol_csv(csv_vol)

        # ── Per-volume Dice ──
        vol_dices = np.array([v['dice_volume'] for v in vols])

        # ── Per-slice Dice (tumor slices only: gt_pixels > 0) ──
        tumor_slices = [s for s in slices if s['gt_pixels'] > 0]
        slice_dices = np.array([s['dice'] for s in tumor_slices])

        # ── Per-slice AUROC (tumor slices with valid AUROC) ──
        slice_aurocs = np.array([s['auroc'] for s in tumor_slices
                                 if not np.isnan(s['auroc'])])

        # ── Size-stratified (per-slice) ──
        size_stats = {}
        for size_name, (lo_bound, hi_bound) in SIZE_BOUNDS.items():
            grp = [s for s in tumor_slices
                   if s['gt_pixels'] > lo_bound and s['gt_pixels'] <= hi_bound]
            # Fix: Small includes gt_pixels >= 1 and <= 494
            if size_name == 'Small':
                grp = [s for s in tumor_slices if 0 < s['gt_pixels'] <= 494]
            elif size_name == 'Medium':
                grp = [s for s in tumor_slices if 494 < s['gt_pixels'] <= 2270]
            else:
                grp = [s for s in tumor_slices if s['gt_pixels'] > 2270]

            grp_dices = [s['dice'] for s in grp]
            grp_aurocs = [s['auroc'] for s in grp if not np.isnan(s['auroc'])]
            size_stats[size_name] = compute_stats_for_group(grp_dices, grp_aurocs)
            size_stats[size_name]['n_slices'] = len(grp)

        summary = {
            'config': tag,
            'model': model,
            'test_set': test_set,
            'n_subjects': len(vols),
            'vol_dice': compute_stats_for_group(vol_dices.tolist(), []),
            'slice_dice': compute_stats_for_group(slice_dices.tolist(), []),
            'slice_auroc': compute_stats_for_group([], slice_aurocs.tolist()),
            'size_stats': size_stats,
            'n_tumor_slices': len(tumor_slices),
        }
        all_summaries.append(summary)

        # Print per-config
        print(f"\n{'─'*100}")
        print(f"  {tag}  (n={len(vols)} subjects, {len(tumor_slices)} tumor slices)")
        print(f"{'─'*100}")

        vd = summary['vol_dice']
        sd = summary['slice_dice']
        sa = summary['slice_auroc']

        print(f"  Vol Dice   median±IQR: {vd.get('dice_median',0):.4f} [{vd.get('dice_q1',0):.4f}–{vd.get('dice_q3',0):.4f}]"
              f"   95%CI: [{vd.get('dice_ci_lo',0):.4f}–{vd.get('dice_ci_hi',0):.4f}]")
        print(f"  Slice Dice median±IQR: {sd.get('dice_median',0):.4f} [{sd.get('dice_q1',0):.4f}–{sd.get('dice_q3',0):.4f}]"
              f"   95%CI: [{sd.get('dice_ci_lo',0):.4f}–{sd.get('dice_ci_hi',0):.4f}]")
        print(f"  Slice AUROC median±IQR: {sa.get('auroc_median',0):.4f} [{sa.get('auroc_q1',0):.4f}–{sa.get('auroc_q3',0):.4f}]"
              f"   95%CI: [{sa.get('auroc_ci_lo',0):.4f}–{sa.get('auroc_ci_hi',0):.4f}]")

        for sz in ['Small', 'Medium', 'Large']:
            ss = size_stats[sz]
            n_s = ss['n_slices']
            d_str = f"{ss.get('dice_median',0):.4f} [{ss.get('dice_q1',0):.4f}–{ss.get('dice_q3',0):.4f}]" if 'dice_median' in ss else "N/A"
            a_str = f"{ss.get('auroc_median',0):.4f} [{ss.get('auroc_q1',0):.4f}–{ss.get('auroc_q3',0):.4f}]" if 'auroc_median' in ss else "N/A"
            print(f"    {sz:<7} (n={n_s:>5}): Dice {d_str}  AUROC {a_str}")

    # ── Grand summary table ──
    print(f"\n\n{'='*200}")
    print("COMPLETE RESULTS TABLE  (BraTS tumor GT, at=0.01)")
    print(f"{'='*200}")

    hdr = (f"{'Model':<22} {'Test':<10} "
           f"{'Vol Dice med[IQR]':>28} {'Vol Dice med[95%CI]':>28} "
           f"{'Slice Dice med[IQR]':>28} {'Slice Dice med[95%CI]':>28} "
           f"{'Slice AUROC med[IQR]':>28} {'Slice AUROC med[95%CI]':>28}")
    print(hdr)
    print('─' * len(hdr))

    for s in all_summaries:
        vd = s['vol_dice']
        sd = s['slice_dice']
        sa = s['slice_auroc']
        print(f"{s['model']:<22} {s['test_set']:<10} "
              f"{vd.get('dice_median',0):.4f} [{vd.get('dice_q1',0):.4f}–{vd.get('dice_q3',0):.4f}] "
              f"{vd.get('dice_median',0):.4f} [{vd.get('dice_ci_lo',0):.4f}–{vd.get('dice_ci_hi',0):.4f}] "
              f"{sd.get('dice_median',0):.4f} [{sd.get('dice_q1',0):.4f}–{sd.get('dice_q3',0):.4f}] "
              f"{sd.get('dice_median',0):.4f} [{sd.get('dice_ci_lo',0):.4f}–{sd.get('dice_ci_hi',0):.4f}] "
              f"{sa.get('auroc_median',0):.4f} [{sa.get('auroc_q1',0):.4f}–{sa.get('auroc_q3',0):.4f}] "
              f"{sa.get('auroc_median',0):.4f} [{sa.get('auroc_ci_lo',0):.4f}–{sa.get('auroc_ci_hi',0):.4f}]")

    # ── Size-stratified table ──
    print(f"\n\n{'='*180}")
    print("SIZE-STRATIFIED RESULTS  (per-slice, Small ≤494px, Medium 494–2270px, Large >2270px)")
    print(f"{'='*180}")

    hdr2 = (f"{'Model':<22} {'Test':<10} "
            f"{'Dice Small':>22} {'Dice Medium':>22} {'Dice Large':>22} "
            f"{'AUROC Small':>22} {'AUROC Medium':>22} {'AUROC Large':>22}")
    print(hdr2)
    print('─' * len(hdr2))

    for s in all_summaries:
        parts = [f"{s['model']:<22} {s['test_set']:<10}"]
        for metric in ['dice', 'auroc']:
            for sz in ['Small', 'Medium', 'Large']:
                ss = s['size_stats'][sz]
                key_m = f'{metric}_median'
                key_q1 = f'{metric}_q1'
                key_q3 = f'{metric}_q3'
                if key_m in ss:
                    parts.append(f"{ss[key_m]:.4f} [{ss[key_q1]:.4f}–{ss[key_q3]:.4f}]")
                else:
                    parts.append(f"{'N/A':>22}")
        print(' '.join(parts))

    # ── Save summary JSON ──
    json_path = EVAL_DIR / 'summary_comprehensive.json'
    # Convert numpy types for JSON serialization
    def to_serializable(obj):
        if isinstance(obj, (np.floating, np.float64)):
            return float(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    with open(json_path, 'w') as f:
        json.dump(all_summaries, f, indent=2, default=to_serializable)

    # ── Save summary CSV ──
    csv_path = EVAL_DIR / 'summary_comprehensive.csv'
    fieldnames = [
        'model', 'test_set', 'n_subjects', 'n_tumor_slices',
        'vol_dice_median', 'vol_dice_q1', 'vol_dice_q3', 'vol_dice_ci_lo', 'vol_dice_ci_hi',
        'slice_dice_median', 'slice_dice_q1', 'slice_dice_q3', 'slice_dice_ci_lo', 'slice_dice_ci_hi',
        'slice_auroc_median', 'slice_auroc_q1', 'slice_auroc_q3', 'slice_auroc_ci_lo', 'slice_auroc_ci_hi',
        'dice_small_median', 'dice_small_q1', 'dice_small_q3', 'dice_small_n',
        'dice_medium_median', 'dice_medium_q1', 'dice_medium_q3', 'dice_medium_n',
        'dice_large_median', 'dice_large_q1', 'dice_large_q3', 'dice_large_n',
        'auroc_small_median', 'auroc_small_q1', 'auroc_small_q3', 'auroc_small_n',
        'auroc_medium_median', 'auroc_medium_q1', 'auroc_medium_q3', 'auroc_medium_n',
        'auroc_large_median', 'auroc_large_q1', 'auroc_large_q3', 'auroc_large_n',
    ]
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for s in all_summaries:
            row = {
                'model': s['model'], 'test_set': s['test_set'],
                'n_subjects': s['n_subjects'], 'n_tumor_slices': s['n_tumor_slices'],
            }
            for prefix, src in [('vol_dice', s['vol_dice']), ('slice_dice', s['slice_dice'])]:
                for k in ['dice_median', 'dice_q1', 'dice_q3', 'dice_ci_lo', 'dice_ci_hi']:
                    csv_key = f"{prefix}_{k.replace('dice_', '')}"
                    row[csv_key] = f"{src.get(k, ''):.6f}" if k in src else ''
            sa = s['slice_auroc']
            for k in ['auroc_median', 'auroc_q1', 'auroc_q3', 'auroc_ci_lo', 'auroc_ci_hi']:
                csv_key = f"slice_{k}"
                row[csv_key] = f"{sa.get(k, ''):.6f}" if k in sa else ''
            for sz in ['small', 'medium', 'large']:
                ss = s['size_stats'][sz.capitalize()]
                for metric in ['dice', 'auroc']:
                    for k in ['median', 'q1', 'q3']:
                        full_k = f'{metric}_{k}'
                        csv_key = f'{metric}_{sz}_{k}'
                        row[csv_key] = f"{ss.get(full_k, ''):.6f}" if full_k in ss else ''
                    row[f'{metric}_{sz}_n'] = ss.get(f'{metric}_n', ss.get('n_slices', ''))
            w.writerow(row)

    print(f"\nSummary JSON: {json_path}")
    print(f"Summary CSV:  {csv_path}")
    print(f"Per-slice CSVs: {EVAL_DIR}/*_per_slice.csv")
    print(f"Per-volume CSVs: {EVAL_DIR}/*_per_volume.csv")


# ─────────────────────────────── Main ────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--force', action='store_true', help='Re-extract CSVs even if they exist')
    parser.add_argument('--phase2-only', action='store_true', help='Skip Phase 1, only compute stats')
    args = parser.parse_args()

    configs = CONFIGS

    if not args.phase2_only:
        print(f"{'='*80}")
        print("PHASE 1 — Extracting raw metrics from NIfTI predictions")
        print(f"{'='*80}\n")
        run_phase1(configs, n_workers=args.workers, force=args.force)

    run_phase2(configs)


if __name__ == '__main__':
    main()
