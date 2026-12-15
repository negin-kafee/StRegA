#!/usr/bin/env python
"""
Compute slice-level detection AUROC (Soumick's method).

For each slice, the score is mean(diff_map). The label is has_tumor (0/1).
One AUROC per config across all slices.

Size-stratified AUROC uses one-vs-rest:
  positives = tumor slices in that size group
  negatives = ALL non-tumor slices (shared across groups)

Keeps Dice from existing per_slice / per_volume CSVs.
Outputs updated summary JSON + prints table.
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

SIZE_BOUNDS = {
    'Small':  (0, 494),
    'Medium': (494, 2270),
    'Large':  (2270, np.inf),
}


def process_subject(args):
    """Extract per-slice mean recon error + GT tumor pixels for one subject."""
    subj_id, diff_path, gt_h5_path = args

    diff_map = nib.load(str(diff_path)).get_fdata().astype(np.float32)

    with h5py.File(gt_h5_path, 'r') as f:
        gt = f[subj_id][:].astype(np.float32)

    # Resize GT (240→256) with nearest neighbour
    if diff_map.shape != gt.shape:
        scale = [diff_map.shape[i] / gt.shape[i] for i in range(3)]
        gt = zoom(gt, scale, order=0)

    gt_bin = (gt > 0).astype(np.float32)
    anomaly_score = np.clip(diff_map, 0, None)

    n_slices = diff_map.shape[2]
    rows = []
    for s in range(n_slices):
        gt_px = int(gt_bin[:, :, s].sum())
        mean_score = float(np.mean(anomaly_score[:, :, s]))
        rows.append({
            'subject': subj_id,
            'slice': s,
            'gt_pixels': gt_px,
            'has_tumor': gt_px > 0,
            'mean_recon_error': mean_score,
        })
    return rows


def bootstrap_median_ci(data, n_boot=5000, ci=0.95):
    rng = np.random.default_rng(42)
    medians = np.array([np.median(rng.choice(data, size=len(data), replace=True))
                        for _ in range(n_boot)])
    lo = np.percentile(medians, (1 - ci) / 2 * 100)
    hi = np.percentile(medians, (1 + ci) / 2 * 100)
    return float(np.median(data)), float(lo), float(hi)


def compute_dice_stats(dices):
    """Compute median/IQR/CI for a list of dice values."""
    d = np.array(dices)
    q1, med, q3 = np.percentile(d, [25, 50, 75])
    result = {'median': float(med), 'q1': float(q1), 'q3': float(q3), 'n': len(d)}
    if len(d) >= 20:
        _, lo, hi = bootstrap_median_ci(d)
        result['ci_lo'] = lo
        result['ci_hi'] = hi
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    v2_dir = RESULTS_BASE / 'evaluation_v2'

    with h5py.File(GT_H5, 'r') as f:
        gt_keys = set(k for k in f.keys() if k.isdigit())

    all_summaries = []

    for model, test_set, pred_folder in CONFIGS:
        tag = f"{model}_{test_set}"
        pred_dir = RESULTS_BASE / pred_folder

        if not pred_dir.exists():
            print(f"[skip] {tag}: {pred_dir} not found")
            continue

        # ── Phase 1: extract mean recon error per slice ──
        score_csv = EVAL_DIR / f'{pred_folder}_slice_scores.csv'

        if score_csv.exists():
            print(f"[{tag}] Loading cached slice scores...", flush=True)
            rows_all = []
            with open(score_csv, 'r') as f:
                reader = csv.DictReader(f)
                for r in reader:
                    rows_all.append({
                        'subject': r['subject'],
                        'slice': int(r['slice']),
                        'gt_pixels': int(r['gt_pixels']),
                        'has_tumor': r['has_tumor'] == 'True',
                        'mean_recon_error': float(r['mean_recon_error']),
                    })
        else:
            diff_files = sorted(pred_dir.glob('*_diff_map.nii.gz'))
            tasks = []
            for df in diff_files:
                sid = df.name.split('_')[0]
                if sid in gt_keys:
                    tasks.append((sid, str(df), GT_H5))

            print(f"[{tag}] Extracting slice scores from {len(tasks)} subjects...", flush=True)
            t0 = time.time()
            rows_all = []
            with mp.Pool(args.workers) as pool:
                for i, rows in enumerate(pool.imap_unordered(process_subject, tasks)):
                    rows_all.extend(rows)
                    if (i + 1) % 50 == 0 or (i + 1) == len(tasks):
                        print(f"    {i+1}/{len(tasks)}  ({time.time()-t0:.0f}s)", flush=True)

            rows_all.sort(key=lambda r: (r['subject'], r['slice']))

            with open(score_csv, 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=['subject', 'slice', 'gt_pixels', 'has_tumor', 'mean_recon_error'])
                w.writeheader()
                w.writerows(rows_all)
            print(f"  Saved {score_csv.name} ({time.time()-t0:.0f}s)")

        # ── Phase 2: load Dice from v2 CSVs ──
        v2_slice = v2_dir / f'{pred_folder}_per_slice.csv'
        v2_vol = v2_dir / f'{pred_folder}_per_volume.csv'

        slice_dices_by_key = {}
        with open(v2_slice, 'r') as f:
            for r in csv.DictReader(f):
                key = (r['subject'], int(r['slice']))
                slice_dices_by_key[key] = float(r['dice'])

        vol_dices = []
        with open(v2_vol, 'r') as f:
            for r in csv.DictReader(f):
                vol_dices.append(float(r['dice_volume']))

        # ── Phase 3: compute detection AUROC ──
        tumor_rows = [r for r in rows_all if r['has_tumor']]
        nontumor_rows = [r for r in rows_all if not r['has_tumor']]

        all_scores = np.array([r['mean_recon_error'] for r in rows_all])
        all_labels = np.array([1 if r['has_tumor'] else 0 for r in rows_all])

        # Overall slice-level detection AUROC
        if len(np.unique(all_labels)) > 1:
            overall_auroc = float(roc_auc_score(all_labels, all_scores))
        else:
            overall_auroc = float('nan')

        # Negative scores (shared for size-stratified)
        neg_scores = [r['mean_recon_error'] for r in nontumor_rows]

        # ── Dice stats (from v2 data) ──
        # Per-volume Dice
        vol_dice_stats = compute_dice_stats(vol_dices)

        # Per-slice Dice (tumor slices only)
        tumor_slice_dices = []
        for r in tumor_rows:
            key = (r['subject'], r['slice'])
            if key in slice_dices_by_key:
                tumor_slice_dices.append(slice_dices_by_key[key])
        slice_dice_stats = compute_dice_stats(tumor_slice_dices)

        # ── Size-stratified ──
        size_stats = {}
        for grp_name, (lo_bound, hi_bound) in SIZE_BOUNDS.items():
            if grp_name == 'Small':
                grp_rows = [r for r in tumor_rows if 0 < r['gt_pixels'] <= 494]
            elif grp_name == 'Medium':
                grp_rows = [r for r in tumor_rows if 494 < r['gt_pixels'] <= 2270]
            else:
                grp_rows = [r for r in tumor_rows if r['gt_pixels'] > 2270]

            # Dice for this size group
            grp_dices = []
            for r in grp_rows:
                key = (r['subject'], r['slice'])
                if key in slice_dices_by_key:
                    grp_dices.append(slice_dices_by_key[key])
            dice_s = compute_dice_stats(grp_dices) if grp_dices else {}

            # Detection AUROC: positives = this group, negatives = ALL non-tumor
            grp_scores = [r['mean_recon_error'] for r in grp_rows]
            combined_scores = np.array(grp_scores + neg_scores)
            combined_labels = np.array([1]*len(grp_scores) + [0]*len(neg_scores))
            if len(np.unique(combined_labels)) > 1 and len(grp_scores) > 0:
                grp_auroc = float(roc_auc_score(combined_labels, combined_scores))
            else:
                grp_auroc = float('nan')

            size_stats[grp_name] = {
                'n_slices': len(grp_rows),
                'dice': dice_s,
                'auroc': grp_auroc,
            }

        summary = {
            'config': tag,
            'model': model,
            'test_set': test_set,
            'n_subjects': len(vol_dices),
            'n_tumor_slices': len(tumor_rows),
            'n_nontumor_slices': len(nontumor_rows),
            'vol_dice': vol_dice_stats,
            'slice_dice': slice_dice_stats,
            'detection_auroc': overall_auroc,
            'size_stats': size_stats,
        }
        all_summaries.append(summary)

        # Print
        vd = vol_dice_stats
        sd = slice_dice_stats
        print(f"\n  {tag}")
        print(f"    Vol Dice:       {vd['median']:.3f} [{vd['q1']:.3f}–{vd['q3']:.3f}]")
        print(f"    Slice Dice:     {sd['median']:.3f} [{sd['q1']:.3f}–{sd['q3']:.3f}]")
        print(f"    Detection AUROC: {overall_auroc:.4f}")
        for grp in ['Small', 'Medium', 'Large']:
            ss = size_stats[grp]
            d = ss['dice']
            print(f"    {grp:>7} (n={ss['n_slices']:,}): Dice {d.get('median',0):.3f} [{d.get('q1',0):.3f}–{d.get('q3',0):.3f}]  AUROC {ss['auroc']:.4f}")

    # Save summary
    with open(EVAL_DIR / 'summary_v3.json', 'w') as f:
        json.dump(all_summaries, f, indent=2, default=str)
    print(f"\nSaved {EVAL_DIR / 'summary_v3.json'}")


if __name__ == '__main__':
    main()
