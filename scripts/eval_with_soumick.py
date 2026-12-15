"""Bridge: convert one config's .scores.h5 -> per-subject .npz files in the layout
that scripts/compute_metrics_soumick.py expects, then invoke that script.

For each subject:
  - anomaly_maps : (N, H, W) float32 in the GT native frame (bilinear-resampled from 256)
  - gt_masks     : (N, H, W) uint8 binary (>0)
  - slice_ids    : (N,) int

After Soumick's script writes its CSVs, we move them to results/paper_full_soumick/{cfg}/
and remove the raw_predictions temp dir.
"""
import argparse, os, shutil, subprocess, tempfile, sys
import numpy as np
import h5py
import torch
import torch.nn.functional as F


def resize_bilinear(arr, h, w):
    t = torch.from_numpy(arr.astype(np.float32))[:, None]
    r = F.interpolate(t, size=(h, w), mode='bilinear', align_corners=False)
    return r[:, 0].numpy()


def resize_nearest(arr, h, w):
    t = torch.from_numpy(arr.astype(np.float32))[:, None]
    r = F.interpolate(t, size=(h, w), mode='nearest')
    return r[:, 0].numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores_h5', required=True)
    ap.add_argument('--gt', default='/project/detectanomaly/training/h5_strega/brats_tumor_gt.h5')
    ap.add_argument('--out_dir', required=True, help='Destination for metrics_summary.csv etc')
    ap.add_argument('--threshold', type=float, default=None,
                    help='If set, fix threshold; else Soumick script will sweep for optimum.')
    ap.add_argument('--keep_npz', action='store_true')
    ap.add_argument('--use_mask', action='store_true',
                    help='Feed paper-faithful binary mask (clamp+Otsu+area-open+brain-mask) '
                         'nearest-resized to native, instead of continuous score. Soumick '
                         'script is then forced to threshold=0.5 (pure metric computation).')
    ap.add_argument('--soumick_script',
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         'compute_metrics_soumick.py'))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tmpdir = tempfile.mkdtemp(prefix='strega_npz_', dir=args.out_dir)
    raw_dir = os.path.join(tmpdir, 'raw_predictions')
    os.makedirs(raw_dir, exist_ok=True)
    print(f'staging npz files in {raw_dir}', flush=True)

    with h5py.File(args.scores_h5, 'r') as fp, h5py.File(args.gt, 'r') as fg:
        subj_keys = sorted(set(fp.keys()) & set(fg.keys()))
        for i, k in enumerate(subj_keys):
            gt = fg[k][...]
            if gt.shape[-1] < gt.shape[0]:
                gt = np.moveaxis(gt, -1, 0)
            gt = (gt > 0).astype(np.uint8)
            if args.use_mask:
                mask256 = fp[k]['mask'][...].astype(np.uint8)   # (D,256,256), 0/1
                D = min(mask256.shape[0], gt.shape[0])
                mask256 = mask256[:D]; gt = gt[:D]
                h, w = gt.shape[1], gt.shape[2]
                amap = resize_nearest(mask256, h, w).astype(np.float32)
            else:
                score256 = fp[k]['score'][...].astype(np.float32)   # (D,256,256)
                D = min(score256.shape[0], gt.shape[0])
                score256 = score256[:D]; gt = gt[:D]
                h, w = gt.shape[1], gt.shape[2]
                amap = resize_bilinear(score256, h, w).astype(np.float32)
            slice_ids = np.arange(D, dtype=np.int32)
            np.savez(os.path.join(raw_dir, f'{k}.npz'),
                     anomaly_maps=amap, gt_masks=gt, slice_ids=slice_ids)
            if (i + 1) % 50 == 0 or i + 1 == len(subj_keys):
                print(f'  staged {i+1}/{len(subj_keys)}', flush=True)

    cmd = ['python', args.soumick_script, '--raw_dir', raw_dir, '--output_dir', args.out_dir]
    if args.use_mask:
        cmd += ['--threshold', '0.5']
    elif args.threshold is not None:
        cmd += ['--threshold', str(args.threshold)]
    print(f'\n>>> running: {" ".join(cmd)}\n', flush=True)
    rc = subprocess.call(cmd)

    if not args.keep_npz:
        shutil.rmtree(tmpdir, ignore_errors=True)
        print(f'removed staging dir {tmpdir}')

    sys.exit(rc)


if __name__ == '__main__':
    main()
