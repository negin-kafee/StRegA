#!/usr/bin/env python
"""StRegA inference v3 — paper-faithful dataset-wide z-score normalization.

Wraps scripts/v3/inference_v3.py exactly the way scripts/run_inference.py wraps
inference.py, but loads dataset-wide (mean, std) from --norm_stats JSON and sets
them as attributes on detect_anomalies / detect_anomalies_wrapped before running.
"""
import argparse
import json
import os
import sys
import time

import h5py as h5
import numpy as np
import torch

# repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
# v3 dir for sibling imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from inference_v3 import (  # noqa: E402
    DEFAULT_ANOMALY_THRESHOLD,
    detect_anomalies,
    detect_anomalies_wrapped,
    get_nifti_files,
    load_h5_subjects,
    load_model_from_checkpoint,
    load_model_from_huggingface,
    preprocess_volume,
    preprocess_volume_from_array,
    process_single_volume,
    process_single_volume_wrapped,
    save_results,
    save_results_to_h5,
)


def main():
    p = argparse.ArgumentParser(description='StRegA v3 inference (paper-faithful normalization)')
    p.add_argument('--input', '-i', required=True)
    p.add_argument('--output', '-o', required=True)
    p.add_argument('--input_format', default='auto', choices=['auto', 'nifti', 'h5'])
    p.add_argument('--h5_region', default=None)
    p.add_argument('--h5_indices', default=None)
    p.add_argument('--checkpoint', '-c', default=None)
    p.add_argument('--checkpoint_format', default='pth.tar', choices=['pth.tar', 'ptrh'])
    p.add_argument('--fmap_sizes', type=int, nargs='+', default=[64, 128, 256])
    p.add_argument('--z_dim', type=int, default=256)
    p.add_argument('--device', '-d', default='cuda:0')
    p.add_argument('--area_threshold', type=int, default=256)
    p.add_argument('--anomaly_threshold', type=float, default=DEFAULT_ANOMALY_THRESHOLD)
    p.add_argument('--batch_size', type=int, default=1)
    p.add_argument('--num_workers', type=int, default=0)
    p.add_argument('--norm_stats', required=True, help='JSON from compute_norm_stats.py (used at TRAINING time)')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    sys.stdout.reconfigure(line_buffering=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    if 'cuda' in args.device and not torch.cuda.is_available():
        device = torch.device('cpu')
    else:
        device = torch.device(args.device)
    print(f'device: {device}', flush=True)

    with open(args.norm_stats) as fp:
        stats = json.load(fp)
    mean, std = float(stats['mean']), float(stats['std'])
    print(f'norm: mean={mean:.4f} std={std:.4f} (from {args.norm_stats})', flush=True)

    # Inject mean/std as attributes on the v3 detect functions (consumed inside them)
    detect_anomalies._norm_mean = mean
    detect_anomalies._norm_std  = std
    detect_anomalies_wrapped._norm_mean = mean
    detect_anomalies_wrapped._norm_std  = std

    if args.checkpoint:
        print(f'loading checkpoint: {args.checkpoint}', flush=True)
        model = load_model_from_checkpoint(
            args.checkpoint, device, args.checkpoint_format,
            fmap_sizes=tuple(args.fmap_sizes), z_dim=args.z_dim,
        )
    else:
        model = load_model_from_huggingface(device)

    # Detect input format
    fmt = args.input_format
    if fmt == 'auto':
        fmt = 'h5' if args.input.endswith(('.h5', '.hdf5')) else 'nifti'

    # h5 indices
    h5_indices = None
    if args.h5_indices:
        s = args.h5_indices.strip()
        if s.count('-') == 1 and not s.startswith('-'):
            a, b = s.split('-')
            h5_indices = list(range(int(a), int(b) + 1))
        else:
            h5_indices = [int(x) for x in s.split(',') if x.strip()]

    t0 = time.time(); n = 0

    if fmt == 'h5':
        out_h5 = args.output.endswith(('.h5', '.hdf5'))
        if out_h5:
            os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
            h5_out = h5.File(args.output, 'w')
        else:
            os.makedirs(args.output, exist_ok=True)
            h5_out = None

        try:
            for key, vol in load_h5_subjects(args.input, args.h5_region, h5_indices):
                print(f'  subj {key}', flush=True)
                volume, original_shape = preprocess_volume_from_array(vol)
                anom, diff, recon, _ = process_single_volume_wrapped(
                    model, volume, device, args.area_threshold, args.anomaly_threshold, is_wrapped=False,
                )
                if out_h5:
                    save_results_to_h5(h5_out, anom, diff, recon, original_shape, key)
                else:
                    save_results(args.output, anom, diff, recon, original_shape, np.eye(4), str(key))
                n += 1
        finally:
            if out_h5 and h5_out is not None:
                h5_out.close()
    else:
        os.makedirs(args.output, exist_ok=True)
        for nifti_path in get_nifti_files(args.input):
            print(f'  {nifti_path}', flush=True)
            volume, affine, original_shape = preprocess_volume(nifti_path)
            anom, diff, recon, _ = process_single_volume_wrapped(
                model, volume, device, args.area_threshold, args.anomaly_threshold, is_wrapped=False,
            )
            base = os.path.splitext(os.path.basename(nifti_path))[0].replace('.nii', '')
            save_results(args.output, anom, diff, recon, original_shape, affine, base)
            n += 1

    dt = time.time() - t0
    print(f'done. n={n}  total={dt:.1f}s ({dt/max(n,1):.2f}s/subj)')


if __name__ == '__main__':
    main()
