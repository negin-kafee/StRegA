#!/usr/bin/env python
"""StRegA v2 — Synthetic anomalous test set construction (Paper Sec 3.3.1).

Recipe (verbatim from paper):
  For 20 (MOOD_healthy, BraTS_tumour) pairs:
    M = B * S         (extract tumour pixels from raw BraTS using GT mask)
    M = (M - min) / (max - min)        (intensity normalisation to [0, 1])
    M -> resize axially to 256x256
    A' = A + M        (superimpose on raw MOOD healthy volume)

We then re-run FAST on A' and feed the segmentation map into the trained model.
The ground-truth mask for evaluation is the resampled BraTS S in MOOD space.

Outputs:
  <out_dir>/synth_<mood_id>_<brats_id>_t1.nii.gz   (raw synthetic volume A')
  <out_dir>/synth_<mood_id>_<brats_id>_gt.nii.gz   (binary tumour GT in same space)
  <out_dir>/manifest.csv                            (pairs + params)
"""
import os, sys, csv, argparse, random
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy.ndimage import zoom

MOOD_RAW   = Path('/project/detectanomaly/datasets/MOOD/raw')
BRATS_RAW  = Path('/project/detectanomaly/datasets/BraTS/raw')
OUT_DEFAULT = Path('/project/detectanomaly/training/repos/StRegA/results_v2/synth_test/raw')

def resize_to(vol, target_shape, order=1):
    if vol.shape == target_shape:
        return vol
    factors = [t/s for t, s in zip(target_shape, vol.shape)]
    return zoom(vol, factors, order=order)

def build_pair(mood_path: Path, brats_subj_dir: Path, out_dir: Path, seed: int):
    mood_img = nib.load(str(mood_path))
    A = mood_img.get_fdata().astype(np.float32)        # MOOD healthy (256^3, ~[-0.5,1.1])

    bsubj = brats_subj_dir.name
    B  = nib.load(str(brats_subj_dir / f'{bsubj}_t1.nii.gz')).get_fdata().astype(np.float32)
    S  = nib.load(str(brats_subj_dir / f'{bsubj}_seg.nii.gz')).get_fdata().astype(np.float32)
    Sb = (S > 0).astype(np.float32)                    # binary tumour (any class >0)

    if Sb.sum() < 50:
        return None  # too small / empty tumour

    # Extract tumour pixels
    M = B * Sb
    if M.max() <= 0:
        return None
    # Normalise to [0,1] over tumour pixels only
    nz = M[Sb > 0]
    lo, hi = float(nz.min()), float(nz.max())
    M = (M - lo) / (hi - lo + 1e-8) * Sb               # zero outside mask
    M = np.clip(M, 0.0, 1.0)

    # Resample BraTS tumour to MOOD shape (256^3) — paper says 256x256 in-plane;
    # we extend to 256 z to match MOOD. Use nearest for binary mask, linear for intensity.
    target_shape = A.shape
    M_r  = resize_to(M,  target_shape, order=1)
    Sb_r = (resize_to(Sb, target_shape, order=0) > 0.5).astype(np.float32)
    # zero tumour intensity outside resampled mask (linear interp can leak)
    M_r = M_r * Sb_r

    # Superimpose
    Aprime = A + M_r

    # Save
    out_dir.mkdir(parents=True, exist_ok=True)
    mood_id  = mood_path.stem.replace('.nii','')
    pair_id  = f'{mood_id}__{bsubj}'
    nib.save(nib.Nifti1Image(Aprime.astype(np.float32), mood_img.affine, mood_img.header),
             str(out_dir / f'synth_{pair_id}_t1.nii.gz'))
    nib.save(nib.Nifti1Image(Sb_r.astype(np.float32), mood_img.affine, mood_img.header),
             str(out_dir / f'synth_{pair_id}_gt.nii.gz'))
    return {
        'pair_id': pair_id, 'mood_id': mood_id, 'brats_id': bsubj,
        'tumour_voxels_resampled': int(Sb_r.sum()),
        'mood_min': float(A.min()), 'mood_max': float(A.max()),
        'brats_tumour_min': lo, 'brats_tumour_max': hi,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out_dir', type=Path, default=OUT_DEFAULT)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    # Held-out MOOD: last N alphabetical (deterministic, will not collide with training set
    # ordering used by builders that processed sorted file list)
    mood_files  = sorted(MOOD_RAW.glob('*.nii.gz'))
    mood_pick   = mood_files[-args.n:]
    # BraTS: random N with fixed seed from those whose seg has tumour
    brats_subjs = sorted([d for d in BRATS_RAW.iterdir() if d.is_dir()])
    rng.shuffle(brats_subjs)
    brats_pick  = brats_subjs[:args.n]

    print(f'Pairing {len(mood_pick)} MOOD volumes with {len(brats_pick)} BraTS volumes')
    rows = []
    for i, (m, b) in enumerate(zip(mood_pick, brats_pick)):
        print(f'[{i+1}/{args.n}] {m.name}  +  {b.name}', flush=True)
        r = build_pair(m, b, args.out_dir, args.seed + i)
        if r is None:
            print('   skipped (empty/small tumour)')
            continue
        rows.append(r)

    manifest = args.out_dir / 'manifest.csv'
    with open(manifest, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f'Wrote {len(rows)} pairs and manifest -> {manifest}')

if __name__ == '__main__':
    main()
