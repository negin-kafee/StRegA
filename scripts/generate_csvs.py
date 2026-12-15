#!/usr/bin/env python
"""Generate per-volume classification and per-slice Dice CSVs from inference results."""

import nibabel as nib
import numpy as np
import h5py
import csv
from pathlib import Path
from scipy.ndimage import zoom

RESULTS_DIR = Path('results/fast')
GT_PATH = '/project/detectanomaly/training/h5_strega/brats_tumor_gt.h5'

CONFIGS = [
    ('mood_3t', 'BraTS_T1', 'mood_3t_brats_t1'),
    ('mood_ixi_3t', 'BraTS_T1', 'mood_ixi_3t_brats_t1'),
    ('mood_ixi_3t_15t', 'BraTS_T1', 'mood_ixi_3t_15t_brats_t1'),
    ('mood_ixi_3t_t1t2', 'BraTS_T1', 'mood_ixi_3t_t1t2_brats_t1'),
    ('ixi_3t_t2', 'BraTS_T2', 'ixi_3t_t2_brats_t2'),
    ('ixi_15t_t2', 'BraTS_T2', 'ixi_15t_t2_brats_t2'),
    ('ixi_3t_15t_t2', 'BraTS_T2', 'ixi_3t_15t_t2_brats_t2'),
    ('mood_ixi_3t_t1t2', 'BraTS_T2', 'mood_ixi_3t_t1t2_brats_t2'),
    ('mood_ixi_all', 'BraTS_T1', 'mood_ixi_all_brats_t1'),
    ('mood_ixi_all', 'BraTS_T2', 'mood_ixi_all_brats_t2'),
]


def main():
    gt_h5 = h5py.File(GT_PATH, 'r')
    gt_keys = sorted([k for k in gt_h5.keys() if k.isdigit()])

    vol_rows = []
    slice_rows = []

    for model, test_set, pred_folder in CONFIGS:
        pred_dir = RESULTS_DIR / pred_folder
        if not pred_dir.exists():
            print(f'SKIP {pred_folder} - not found')
            continue

        pred_files = sorted(pred_dir.glob('*_anomaly_mask.nii.gz'))
        print(f'{model} / {test_set}: {len(pred_files)} files')

        for pred_file in pred_files:
            subj_id = pred_file.name.split('_')[0]
            if subj_id not in gt_keys:
                continue

            pred = nib.load(str(pred_file)).get_fdata()
            gt = (gt_h5[subj_id][:] > 0).astype(np.float32)

            # Resize if needed
            if pred.shape != gt.shape:
                scale = [gt.shape[i] / pred.shape[i] for i in range(3)]
                pred = zoom(pred, scale, order=1)

            pred_bin = (pred > 0).astype(np.float32)

            # --- Per-volume ---
            intersection = np.sum(pred_bin * gt)
            dice = (2 * intersection) / (np.sum(pred_bin) + np.sum(gt) + 1e-8)
            gt_has_tumor = int(np.sum(gt) > 0)
            pred_has_tumor = int(np.sum(pred_bin) > 0)
            pred_voxel_count = int(np.sum(pred_bin))
            gt_voxel_count = int(np.sum(gt))

            vol_rows.append({
                'model': model,
                'test_set': test_set,
                'subject_id': subj_id,
                'gt_has_tumor': gt_has_tumor,
                'pred_has_tumor': pred_has_tumor,
                'dice': round(float(dice), 6),
                'gt_voxel_count': gt_voxel_count,
                'pred_voxel_count': pred_voxel_count,
            })

            # --- Per-slice (axial, axis=2) ---
            n_slices = gt.shape[2]
            for s in range(n_slices):
                gt_slice = gt[:, :, s]
                pred_slice = pred_bin[:, :, s]
                gt_s = int(np.sum(gt_slice) > 0)
                pred_s = int(np.sum(pred_slice) > 0)
                im_sum = np.sum(gt_slice) + np.sum(pred_slice)
                if im_sum == 0:
                    s_dice = 1.0
                else:
                    s_dice = float(2 * np.sum(gt_slice * pred_slice) / im_sum)

                slice_rows.append({
                    'model': model,
                    'test_set': test_set,
                    'subject_id': subj_id,
                    'slice_id': s,
                    'gt_has_tumor': gt_s,
                    'pred_has_tumor': pred_s,
                    'dice': round(s_dice, 6),
                })

    gt_h5.close()

    # Write per-volume CSV
    vol_csv = RESULTS_DIR / 'per_volume_classification.csv'
    vol_fields = ['model', 'test_set', 'subject_id', 'gt_has_tumor', 'pred_has_tumor',
                  'dice', 'gt_voxel_count', 'pred_voxel_count']
    with open(vol_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=vol_fields)
        w.writeheader()
        w.writerows(vol_rows)
    print(f'\nPer-volume CSV: {vol_csv} ({len(vol_rows)} rows)')

    # Write per-slice CSV
    slice_csv = RESULTS_DIR / 'per_slice_dice.csv'
    slice_fields = ['model', 'test_set', 'subject_id', 'slice_id',
                    'gt_has_tumor', 'pred_has_tumor', 'dice']
    with open(slice_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=slice_fields)
        w.writeheader()
        w.writerows(slice_rows)
    print(f'Per-slice CSV:  {slice_csv} ({len(slice_rows)} rows)')

    # Quick classification summary
    print('\n=== Classification Summary (per-volume) ===')
    from collections import defaultdict
    stats = defaultdict(lambda: {'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0})
    for r in vol_rows:
        key = (r['model'], r['test_set'])
        if r['gt_has_tumor'] and r['pred_has_tumor']:
            stats[key]['tp'] += 1
        elif not r['gt_has_tumor'] and r['pred_has_tumor']:
            stats[key]['fp'] += 1
        elif not r['gt_has_tumor'] and not r['pred_has_tumor']:
            stats[key]['tn'] += 1
        else:
            stats[key]['fn'] += 1

    for (model, test_set), s in sorted(stats.items()):
        total = s['tp'] + s['fp'] + s['tn'] + s['fn']
        acc = (s['tp'] + s['tn']) / total if total else 0
        print(f"  {model:25s} {test_set:10s}  TP={s['tp']:3d} FP={s['fp']:3d} TN={s['tn']:3d} FN={s['fn']:3d}  Acc={acc:.3f}")


if __name__ == '__main__':
    main()
