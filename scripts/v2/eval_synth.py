#!/usr/bin/env python
"""v2 — Compute Dice on synthetic test results.

Loads anomaly_mask.nii.gz from inference output, matches by pair_id from
pair_ids.txt, and computes per-volume Dice against synth_<pair>_gt.nii.gz.
Reports mean/median/std/best/worst.

Also computes a sweep over thresholds applied to the diff_map (no Otsu) for a
"best-threshold" Dice, and prints both numbers.
"""
import argparse, csv
from pathlib import Path
import numpy as np
import nibabel as nib

def dice(a, b):
    a = a.astype(bool); b = b.astype(bool)
    inter = (a & b).sum()
    s = a.sum() + b.sum()
    return 0.0 if s == 0 else 2.0 * inter / s

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results_dir', type=Path, required=True,
                    help='dir with <idx>_anomaly_mask.nii.gz and <idx>_diff_map.nii.gz')
    ap.add_argument('--gt_dir',  type=Path,
                    default=Path('/project/detectanomaly/training/repos/StRegA/results_v2/synth_test/raw'))
    ap.add_argument('--ids_file', type=Path,
                    default=Path('/project/detectanomaly/training/repos/StRegA/results_v2/synth_test/pair_ids.txt'))
    ap.add_argument('--out_csv', type=Path, default=None)
    args = ap.parse_args()

    id_map = {}
    with open(args.ids_file) as fh:
        for line in fh:
            idx, pair = line.strip().split('\t')
            id_map[idx] = pair

    rows = []
    for idx, pair in sorted(id_map.items()):
        mfile = args.results_dir / f'{idx}_anomaly_mask.nii.gz'
        dfile = args.results_dir / f'{idx}_diff_map.nii.gz'
        # pair already has "synth_" prefix from pack_synth_h5.py
        gname = pair if pair.startswith('synth_') else f'synth_{pair}'
        gfile = args.gt_dir / f'{gname}_gt.nii.gz'
        if not (mfile.is_file() and gfile.is_file()):
            print(f'MISSING: {idx} {pair} (mask={mfile.is_file()} gt={gfile.is_file()})')
            continue
        m  = nib.load(str(mfile)).get_fdata()
        gt = nib.load(str(gfile)).get_fdata()
        # ensure same shape (inference may have CropOrPad to 256)
        if m.shape != gt.shape:
            from scipy.ndimage import zoom
            f = [m.shape[i]/gt.shape[i] for i in range(3)]
            gt = zoom(gt, f, order=0)
        d_post = dice(m > 0, gt > 0)

        d_best = -1; t_best = None
        if dfile.is_file():
            df = nib.load(str(dfile)).get_fdata()
            df = np.clip(df, 0, None)
            for t in np.arange(0.05, 0.95, 0.05):
                d = dice(df > t, gt > 0)
                if d > d_best:
                    d_best = d; t_best = float(t)
        rows.append({'pair_id': pair, 'dice_post': d_post,
                     'dice_best': d_best, 'thr_best': t_best,
                     'gt_voxels': int((gt > 0).sum()),
                     'pred_voxels': int((m > 0).sum())})

    print(f'{"pair":<60} {"dice_post":>10} {"dice_best":>10} {"thr*":>6}')
    for r in rows:
        print(f'{r["pair_id"][:60]:<60} {r["dice_post"]:>10.4f} {r["dice_best"]:>10.4f} {r["thr_best"]!s:>6}')
    if rows:
        dp = np.array([r['dice_post'] for r in rows])
        db = np.array([r['dice_best'] for r in rows])
        print('-'*100)
        print(f'N={len(rows)}  Dice(post-proc)  mean={dp.mean():.4f}  median={np.median(dp):.4f}  std={dp.std():.4f}  best={dp.max():.4f}')
        print(f'N={len(rows)}  Dice(best thr)   mean={db.mean():.4f}  median={np.median(db):.4f}  std={db.std():.4f}  best={db.max():.4f}')
    if args.out_csv:
        with open(args.out_csv, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        print(f'wrote {args.out_csv}')

if __name__ == '__main__':
    main()
