"""Compute dataset-wide mean/std for the training H5 (paper Sec 3.2.1).

Samples K random axial slices per volume to keep cost low, then computes
mean and std across all sampled voxels (including background = 0).
Saves the stats next to the H5 as <h5>.norm_stats.json.
"""
import argparse, json, os
import h5py
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_path', required=True)
    ap.add_argument('--out', default=None, help='output json (default: <data_path>.norm_stats.json)')
    ap.add_argument('--slices_per_vol', type=int, default=8)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    sums, sumsqs, n = 0.0, 0.0, 0
    mins, maxs = np.inf, -np.inf
    with h5py.File(args.data_path, 'r', swmr=True) as f:
        keys = sorted(f.keys())
        print(f'volumes: {len(keys)}')
        for i, k in enumerate(keys):
            d = f[k]
            D = d.shape[0]
            idx = rng.choice(D, size=min(args.slices_per_vol, D), replace=False)
            for s in idx:
                arr = np.asarray(d[s], dtype=np.float64)
                sums    += arr.sum()
                sumsqs  += (arr * arr).sum()
                n       += arr.size
                mins = min(mins, float(arr.min()))
                maxs = max(maxs, float(arr.max()))
            if i % 50 == 0:
                print(f'  vol {i}/{len(keys)}', flush=True)

    mean = sums / n
    var  = sumsqs / n - mean * mean
    std  = float(np.sqrt(max(var, 1e-12)))
    out = {
        'data_path': args.data_path,
        'n_voxels_sampled': int(n),
        'slices_per_vol': args.slices_per_vol,
        'mean': float(mean),
        'std':  std,
        'min':  mins,
        'max':  maxs,
    }
    out_path = args.out or (args.data_path + '.norm_stats.json')
    with open(out_path, 'w') as fp:
        json.dump(out, fp, indent=2)
    print(json.dumps(out, indent=2))
    print(f'wrote {out_path}')


if __name__ == '__main__':
    main()
