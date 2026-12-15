#!/usr/bin/env python
"""
Convert per-subject *_diff_map.nii.gz inference output + brats_tumor_gt.h5
into per-subject .npz files in soumick's `compute_metrics_soumick.py` format.

Each .npz contains:
  - anomaly_maps : (N_slices, 256, 256) float32 -- positive part of diff_map
  - gt_masks     : (N_slices, 256, 256) uint8   -- binary GT (any tumour class)
  - slice_ids    : (N_slices,) int32

Both prediction and GT live in the model's 256x256 inference space; GT is
center-padded from 240x240 with CropOrPad to match the saved diff_maps.
"""
import argparse
import os
from pathlib import Path
import h5py
import numpy as np
import nibabel as nib
import torchio as tio
import torch


GT_H5 = '/project/detectanomaly/training/h5_strega/brats_tumor_gt.h5'


def crop_or_pad_to_256(vol_3d):
    """vol_3d: (240, 240, 135) or any HxWxD -> (256, 256, D) with center pad/crop on H,W."""
    # torchio expects (C, H, W, D)
    t = torch.tensor(vol_3d).unsqueeze(0).float()
    target = (256, 256, vol_3d.shape[2])
    t2 = tio.CropOrPad(target)(t)
    return t2.squeeze(0).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results_dir', required=True,
                    help='dir with <id>_diff_map.nii.gz files')
    ap.add_argument('--out_dir', required=True,
                    help='output dir for raw_predictions/<id>.npz')
    ap.add_argument('--modality', default='t2', choices=['t1', 't2'],
                    help='kept for naming compatibility; GT is shared')
    args = ap.parse_args()

    res = Path(args.results_dir)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    diff_files = sorted(res.glob('*_diff_map.nii.gz'))
    print(f"Found {len(diff_files)} diff_map files in {res}")

    with h5py.File(GT_H5, 'r') as g:
        gt_keys = set(g.keys())
        n = 0
        for f in diff_files:
            sid = f.name.replace('_diff_map.nii.gz', '')
            if sid not in gt_keys:
                continue
            diff = nib.load(str(f)).get_fdata().astype(np.float32)  # (256,256,D) hopefully
            gt = g[sid][()].astype(np.uint8)                         # (240,240,D)
            # GT -> 256
            gt256 = crop_or_pad_to_256(gt).astype(np.uint8)
            # Sanity check shapes match
            if diff.shape != gt256.shape:
                # If diff was saved at 240 (older runs) -> pad it too
                if diff.shape[:2] == (240, 240):
                    diff = crop_or_pad_to_256(diff).astype(np.float32)
                else:
                    print(f"  shape mismatch {sid}: diff{diff.shape} vs gt{gt256.shape}; skip")
                    continue
            # anomaly map = positive part of diff
            amap = np.clip(diff, 0, None)
            # to (N_slices, H, W)
            amap_s = np.moveaxis(amap, 2, 0)
            gt_s = np.moveaxis(gt256, 2, 0)
            slice_ids = np.arange(amap_s.shape[0], dtype=np.int32)
            np.savez(out / f"{sid}.npz",
                     anomaly_maps=amap_s.astype(np.float32),
                     gt_masks=gt_s,
                     slice_ids=slice_ids)
            n += 1
            if n % 50 == 0:
                print(f"  {n}/{len(diff_files)}")
    print(f"Wrote {n} .npz files -> {out}")


if __name__ == '__main__':
    main()
