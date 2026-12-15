"""Fast post-hoc postprocessing sweep on cached scores.h5 files.

Key speedup: for each (subject, threshold_mode) we compute connected components
ONCE per slice via scipy.ndimage.label, then sweeping area thresholds becomes a
free bincount-filter operation instead of repeated skimage area_opening.

Sweeps:
  - threshold: per-slice Otsu, per-volume Otsu, top-q quantile (1/2/5%),
               fixed value (0.1/0.2/0.5)
  - area     : {0, 16, 64, 128, 256(paper), 512}  px per connected component
"""
import argparse, os, json, time
import numpy as np
import h5py
import torch
import torch.nn.functional as F
from skimage import filters as skf
from scipy import ndimage as ndi


def resize_score(arr, h, w):
    t = torch.from_numpy(arr.astype(np.float32))[:, None]
    r = F.interpolate(t, size=(h, w), mode='bilinear', align_corners=False)
    return r[:, 0].numpy()


def dice(p, g):
    p = p.astype(bool); g = g.astype(bool)
    inter = int((p & g).sum()); s = int(p.sum()) + int(g.sum())
    return 1.0 if s == 0 else 2.0 * inter / s


def thr_per_slice_otsu(score_nat):
    out = np.zeros_like(score_nat, dtype=np.uint8)
    for s in range(score_nat.shape[0]):
        sl = score_nat[s]; pos = sl[sl > 0]
        if pos.size < 50: continue
        try: v = skf.threshold_otsu(pos)
        except Exception: continue
        out[s] = (sl > v).astype(np.uint8)
    return out


def thr_per_volume_otsu(score_nat):
    pos = score_nat[score_nat > 0]
    if pos.size < 100: return np.zeros_like(score_nat, dtype=np.uint8)
    try: v = skf.threshold_otsu(pos)
    except Exception: return np.zeros_like(score_nat, dtype=np.uint8)
    return (score_nat > v).astype(np.uint8)


def thr_top_quantile(score_nat, q):
    pos = score_nat[score_nat > 0]
    if pos.size < 100: return np.zeros_like(score_nat, dtype=np.uint8)
    v = float(np.quantile(pos, 1 - q))
    return ((score_nat > v) & (score_nat > 0)).astype(np.uint8)


def thr_fixed(score_nat, v):
    return (score_nat > v).astype(np.uint8)


def thresholders():
    return [
        ('otsu_slice',   thr_per_slice_otsu),
        ('otsu_volume',  thr_per_volume_otsu),
        ('topq_1pct',    lambda s: thr_top_quantile(s, 0.01)),
        ('topq_2pct',    lambda s: thr_top_quantile(s, 0.02)),
        ('topq_5pct',    lambda s: thr_top_quantile(s, 0.05)),
        ('fixed_0.1',    lambda s: thr_fixed(s, 0.1)),
        ('fixed_0.2',    lambda s: thr_fixed(s, 0.2)),
        ('fixed_0.5',    lambda s: thr_fixed(s, 0.5)),
    ]


def precompute_components(mask):
    """Per slice: connected components (8-connectivity) + size of each."""
    struct = np.ones((3, 3), dtype=np.uint8)
    out = []
    for s in range(mask.shape[0]):
        if not mask[s].any():
            out.append(None); continue
        lbl, n = ndi.label(mask[s], structure=struct)
        if n == 0:
            out.append(None); continue
        sizes = np.bincount(lbl.ravel(), minlength=n + 1)
        out.append((lbl, sizes))
    return out


def apply_area_filter(comps, area_k, shape):
    out = np.zeros(shape, dtype=np.uint8)
    if area_k <= 0:
        for s, c in enumerate(comps):
            if c is None: continue
            out[s] = (c[0] > 0).astype(np.uint8)
        return out
    for s, c in enumerate(comps):
        if c is None: continue
        lbl, sizes = c
        keep = np.zeros(sizes.size, dtype=bool)
        keep[sizes >= area_k] = True
        keep[0] = False  # background
        if not keep.any(): continue
        out[s] = keep[lbl].astype(np.uint8)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores_h5', required=True)
    ap.add_argument('--gt', default='/project/detectanomaly/training/h5_strega/brats_tumor_gt.h5')
    ap.add_argument('--name', required=True)
    ap.add_argument('--out_json', required=True)
    ap.add_argument('--n_val', type=int, default=50)
    ap.add_argument('--areas', type=int, nargs='+', default=[0, 16, 64, 128, 256, 512])
    ap.add_argument('--max_subj', type=int, default=0)
    ap.add_argument('--clamp', type=float, default=0.0,
                    help='Paper clamp: pixels with score > this are set to 1.0 BEFORE thresholding. '
                         '0.0 disables. Paper uses 0.2.')
    args = ap.parse_args()

    thr_list = thresholders()
    print(f'sweeping {len(thr_list)} thresholds × {len(args.areas)} areas '
          f'= {len(thr_list)*len(args.areas)} combos on {args.name}', flush=True)

    vol_dice = {f'{tn}|area{an}': [] for tn, _ in thr_list for an in args.areas}
    slice_dice = {f'{tn}|area{an}': {'all': [], 'S': [], 'M': [], 'L': []}
                  for tn, _ in thr_list for an in args.areas}

    t0 = time.time()
    with h5py.File(args.scores_h5, 'r') as fp, h5py.File(args.gt, 'r') as fg:
        subj_keys = sorted(set(fp.keys()) & set(fg.keys()))
        if args.max_subj > 0: subj_keys = subj_keys[:args.max_subj]

        for i, k in enumerate(subj_keys):
            score256 = fp[k]['score'][...].astype(np.float32)
            gt = fg[k][...]
            if gt.shape[-1] < gt.shape[0]:
                gt = np.moveaxis(gt, -1, 0)
            gt = (gt > 0).astype(np.uint8)
            D = min(score256.shape[0], gt.shape[0])
            score256 = score256[:D]; gt = gt[:D]
            h, w = gt.shape[1], gt.shape[2]
            score_nat = resize_score(score256, h, w)
            if args.clamp > 0:
                score_nat = np.where(score_nat > args.clamp, 1.0, score_nat).astype(np.float32)

            # Per-slice GT size + bucket precomputed once per subject
            slice_pos = []
            for s in range(D):
                sz = int(gt[s].sum())
                if sz > 0:
                    slice_pos.append((s, sz, 'S' if sz <= 494 else ('M' if sz <= 2270 else 'L')))

            for tn, tf in thr_list:
                mask_raw = tf(score_nat)
                comps = precompute_components(mask_raw)
                for an in args.areas:
                    m = apply_area_filter(comps, an, mask_raw.shape)
                    cname = f'{tn}|area{an}'
                    vol_dice[cname].append(dice(m, gt))
                    for (s, sz, bkt) in slice_pos:
                        d = dice(m[s], gt[s])
                        slice_dice[cname]['all'].append(d)
                        slice_dice[cname][bkt].append(d)

            if (i + 1) % 25 == 0 or i + 1 == len(subj_keys):
                el = time.time() - t0
                eta = el / (i + 1) * (len(subj_keys) - i - 1)
                print(f'  [{i+1}/{len(subj_keys)}] {el:.1f}s ETA {eta:.1f}s', flush=True)

    val_idx = list(range(min(args.n_val, len(subj_keys))))
    test_idx = list(range(len(val_idx), len(subj_keys)))

    rows = []
    for cname in vol_dice:
        vd = np.array(vol_dice[cname])
        sds = slice_dice[cname]
        rows.append({
            'combo': cname,
            'oracle_vol_med':  float(np.median(vd)),
            'oracle_vol_mean': float(np.mean(vd)),
            'val_vol_med':     float(np.median(vd[val_idx]))  if val_idx  else float('nan'),
            'test_vol_med':    float(np.median(vd[test_idx])) if test_idx else float('nan'),
            'test_vol_mean':   float(np.mean(vd[test_idx]))   if test_idx else float('nan'),
            'oracle_slice_med': float(np.median(sds['all'])) if sds['all'] else float('nan'),
            'oracle_slice_S':   float(np.median(sds['S']))   if sds['S']   else float('nan'),
            'oracle_slice_M':   float(np.median(sds['M']))   if sds['M']   else float('nan'),
            'oracle_slice_L':   float(np.median(sds['L']))   if sds['L']   else float('nan'),
            'n_subj_test': len(test_idx),
        })

    rows.sort(key=lambda r: -r['oracle_vol_med'])
    chosen = sorted(rows, key=lambda r: -r['val_vol_med'])[0]
    paper = next((r for r in rows if r['combo'] == 'otsu_slice|area256'), None)

    print('\n=== TOP-15 by ORACLE vol-Dice median ===')
    print(f'{"combo":28s} {"o_volM":>7s} {"o_volMu":>8s} {"o_slM":>7s} {"o_slS":>7s} {"o_slMed":>8s} {"o_slL":>7s} {"t_volM":>7s} {"t_volMu":>8s}')
    for r in rows[:15]:
        print(f'{r["combo"]:28s} {r["oracle_vol_med"]:>7.4f} {r["oracle_vol_mean"]:>8.4f} '
              f'{r["oracle_slice_med"]:>7.4f} {r["oracle_slice_S"]:>7.4f} {r["oracle_slice_M"]:>8.4f} {r["oracle_slice_L"]:>7.4f} '
              f'{r["test_vol_med"]:>7.4f} {r["test_vol_mean"]:>8.4f}')

    print(f'\n=== HELD-OUT (val={len(val_idx)} → test={len(test_idx)}) ===')
    print(f'  best-on-val combo: {chosen["combo"]}')
    print(f'    val_vol_med={chosen["val_vol_med"]:.4f}  test_vol_med={chosen["test_vol_med"]:.4f}  test_vol_mean={chosen["test_vol_mean"]:.4f}')
    if paper:
        print(f'  paper combo  (otsu_slice|area256):')
        print(f'    test_vol_med={paper["test_vol_med"]:.4f}  test_vol_mean={paper["test_vol_mean"]:.4f}')

    with open(args.out_json, 'w') as fp:
        json.dump({'name': args.name, 'n_val': len(val_idx), 'n_test': len(test_idx),
                   'chosen': chosen, 'paper': paper, 'all': rows}, fp, indent=2)
    print(f'\nwrote {args.out_json}')


if __name__ == '__main__':
    main()
