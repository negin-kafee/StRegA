"""Compute rich evaluation metrics from per-config scores h5 + GT h5.

For each subject:
  - Predictions: continuous score (D,256,256 fp16) and binary mask (D,256,256 uint8)
    in 256x256 frame.
  - GT: binary tumor mask in native frame (D,h,w), typically 240x240 for BraTS20.

Resamples predictions to GT native frame (nearest for mask, bilinear for score),
then computes:
  - Per-slice Dice (one Dice per 2D slice with any prediction-or-GT activity)
  - Per-volume Dice (one Dice per subject)
  - Per-slice AUROC (one AUROC per 2D slice with both pos/neg GT pixels)

Each metric is reported overall and stratified by GT lesion area in pixels:
  Small  : <= 494 px     (~25%)
  Medium : 494 - 2270 px (~50%)
  Large  : > 2270 px     (~25%)

Outputs a markdown line summary suitable for a results table.
"""
import argparse, os, json
import numpy as np
import h5py
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


def dice(p, g):
    p = p.astype(bool); g = g.astype(bool)
    inter = (p & g).sum()
    s = p.sum() + g.sum()
    if s == 0: return 1.0
    return 2.0 * inter / s


def resize_2d(arr, size, mode):
    """arr: (D,H,W) numpy; returns (D, size[0], size[1])"""
    t = torch.from_numpy(arr.astype(np.float32))[:, None]  # (D,1,H,W)
    r = F.interpolate(t, size=tuple(size), mode=mode,
                      align_corners=False if mode == 'bilinear' else None)
    return r[:, 0].numpy()


def median_ci(values, n_boot=2000, alpha=0.05, seed=0):
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return float('nan'), float('nan'), float('nan'), float('nan'), float('nan')
    med = float(np.median(v))
    q25 = float(np.percentile(v, 25))
    q75 = float(np.percentile(v, 75))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        s = rng.choice(v, size=len(v), replace=True)
        boots[i] = np.median(s)
    lo = float(np.percentile(boots, 100 * (alpha / 2)))
    hi = float(np.percentile(boots, 100 * (1 - alpha / 2)))
    return med, q25, q75, lo, hi


def bucket(size_px):
    if size_px <= 494: return 'S'
    if size_px <= 2270: return 'M'
    return 'L'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores_h5', required=True, help='Per-config scores h5 from infer_grad_score.py --scores_h5')
    ap.add_argument('--gt', default='/project/detectanomaly/training/h5_strega/brats_tumor_gt.h5')
    ap.add_argument('--name', default='config', help='Display name for the row')
    ap.add_argument('--out_json', default=None)
    ap.add_argument('--mask_in_native', action='store_true',
                    help='If set, RE-binarize from continuous score in native frame using per-slice Otsu '
                         '(more accurate than nearest-resizing the 256-frame mask).')
    args = ap.parse_args()

    slice_dices = []   # all per-slice dices on positive-GT slices
    slice_aurocs = []  # all per-slice AUROCs on slices with both classes
    slice_sizes_for_dice = []
    slice_sizes_for_auroc = []
    vol_dices = []
    vol_sizes = []  # total GT voxels per volume

    from skimage import filters as sk_filters

    with h5py.File(args.scores_h5, 'r') as fp, h5py.File(args.gt, 'r') as fg:
        common = sorted(set(fp.keys()) & set(fg.keys()))
        for k in common:
            score256 = fp[k]['score'][...].astype(np.float32)  # (D, 256, 256)
            mask256  = fp[k]['mask' ][...].astype(np.uint8)    # (D, 256, 256)
            gt = fg[k][...]
            if gt.shape[-1] < gt.shape[0]:
                gt = np.moveaxis(gt, -1, 0)
            gt = (gt > 0).astype(np.uint8)  # (Dg, h, w)
            Dg, h, w = gt.shape
            D = min(score256.shape[0], Dg)
            score256 = score256[:D]; mask256 = mask256[:D]; gt = gt[:D]

            # Resample predictions to native frame
            score_nat = resize_2d(score256, (h, w), mode='bilinear')
            if args.mask_in_native:
                # Re-binarize: per-slice Otsu on continuous score in native frame, restricted to brain
                # (we don't have a brain mask in native here, so just use Otsu directly)
                mask_nat = np.zeros_like(gt, dtype=np.uint8)
                for s in range(D):
                    sl = score_nat[s]
                    if sl.max() > 0:
                        try:
                            v = sk_filters.threshold_otsu(sl)
                            mask_nat[s] = (sl > v).astype(np.uint8)
                        except Exception:
                            pass
            else:
                mask_nat = (resize_2d(mask256.astype(np.float32), (h, w), mode='nearest') > 0.5).astype(np.uint8)

            # Per-volume dice
            vol_dices.append(dice(mask_nat, gt))
            vol_sizes.append(int(gt.sum()))

            for s in range(D):
                gt_s = gt[s]
                sz = int(gt_s.sum())
                if sz > 0:
                    slice_dices.append(dice(mask_nat[s], gt_s))
                    slice_sizes_for_dice.append(sz)
                # AUROC needs at least one positive and one negative in GT
                if 0 < sz < gt_s.size:
                    try:
                        au = roc_auc_score(gt_s.flatten(), score_nat[s].flatten())
                    except Exception:
                        au = float('nan')
                    slice_aurocs.append(au)
                    slice_sizes_for_auroc.append(sz)

    slice_dices = np.array(slice_dices)
    slice_aurocs = np.array(slice_aurocs)
    slice_sizes_for_dice = np.array(slice_sizes_for_dice)
    slice_sizes_for_auroc = np.array(slice_sizes_for_auroc)
    vol_dices = np.array(vol_dices)

    def summarize(vals, sizes_arr=None):
        out = {}
        med, q25, q75, lo, hi = median_ci(vals)
        out['overall'] = dict(n=int(len(vals)), median=med, q25=q25, q75=q75, ci_lo=lo, ci_hi=hi)
        if sizes_arr is not None and len(sizes_arr) == len(vals):
            for label, mask in [
                ('small',  sizes_arr <= 494),
                ('medium', (sizes_arr > 494) & (sizes_arr <= 2270)),
                ('large',  sizes_arr > 2270),
            ]:
                sub = vals[mask]
                med, q25, q75, lo, hi = median_ci(sub)
                out[label] = dict(n=int(len(sub)), median=med, q25=q25, q75=q75, ci_lo=lo, ci_hi=hi)
        return out

    results = {
        'name': args.name,
        'n_subjects': int(len(vol_dices)),
        'slice_dice':  summarize(slice_dices,  slice_sizes_for_dice),
        'slice_auroc': summarize(slice_aurocs, slice_sizes_for_auroc),
        'volume_dice': summarize(vol_dices),
    }

    print(f'\n##### {args.name} (n_subj={results["n_subjects"]}) #####')
    for key in ('slice_dice', 'slice_auroc', 'volume_dice'):
        r = results[key]
        ov = r['overall']
        print(f'  {key:12s} overall  n={ov["n"]:5d}  median={ov["median"]:.4f}  IQR=[{ov["q25"]:.4f},{ov["q75"]:.4f}]  95%CI=[{ov["ci_lo"]:.4f},{ov["ci_hi"]:.4f}]')
        for s in ('small','medium','large'):
            if s in r:
                rr = r[s]
                print(f'  {key:12s} {s:7s} n={rr["n"]:5d}  median={rr["median"]:.4f}  IQR=[{rr["q25"]:.4f},{rr["q75"]:.4f}]  95%CI=[{rr["ci_lo"]:.4f},{rr["ci_hi"]:.4f}]')

    if args.out_json:
        with open(args.out_json, 'w') as fp:
            json.dump(results, fp, indent=2)
        print(f'wrote {args.out_json}')


if __name__ == '__main__':
    main()
