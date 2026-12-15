"""Sweep area_threshold in the PAPER's frame (256x256, with clamp + per-slice Otsu).

Apply the full paper postproc (clamp(>0.2→1), per-slice Otsu, area_opening(k))
in the 256-frame, then nearest-resize the binary mask to the native GT frame and
compute Dice. Sweeps only the area_threshold k.

This is the apples-to-apples answer to "smaller area threshold or no opening?".
"""
import argparse, json, time
import numpy as np
import h5py
import torch
import torch.nn.functional as F
from skimage import filters as skf
from scipy import ndimage as ndi


def dice(p, g):
    p = p.astype(bool); g = g.astype(bool)
    inter = int((p & g).sum()); s = int(p.sum()) + int(g.sum())
    return 1.0 if s == 0 else 2.0 * inter / s


def resize_mask_nearest(mask_256, h, w):
    """mask: (D,256,256) uint8 -> (D,h,w) uint8 nearest"""
    t = torch.from_numpy(mask_256.astype(np.float32))[:, None]
    r = F.interpolate(t, size=(h, w), mode='nearest')
    return (r[:, 0].numpy() > 0.5).astype(np.uint8)


def paper_threshold(score_256, clamp):
    """Apply clamp(>clamp -> 1.0) then per-slice Otsu, return raw binary mask (D,256,256)."""
    s = score_256.copy().astype(np.float32)
    if clamp > 0:
        s = np.where(s > clamp, 1.0, s)
    out = np.zeros_like(s, dtype=np.uint8)
    for k in range(s.shape[0]):
        sl = s[k]; pos = sl[sl > 0]
        if pos.size < 50: continue
        try: v = skf.threshold_otsu(pos)
        except Exception: continue
        out[k] = (sl > v).astype(np.uint8)
    return out


def label_sizes(mask):
    """Per-slice connected components + sizes."""
    struct = np.ones((3, 3), dtype=np.uint8)
    out = []
    for k in range(mask.shape[0]):
        if not mask[k].any():
            out.append(None); continue
        lbl, n = ndi.label(mask[k], structure=struct)
        if n == 0: out.append(None); continue
        sizes = np.bincount(lbl.ravel(), minlength=n + 1)
        out.append((lbl, sizes))
    return out


def apply_area(comps, k_thresh, shape):
    out = np.zeros(shape, dtype=np.uint8)
    if k_thresh <= 0:
        for s, c in enumerate(comps):
            if c is None: continue
            out[s] = (c[0] > 0).astype(np.uint8)
        return out
    for s, c in enumerate(comps):
        if c is None: continue
        lbl, sizes = c
        keep = sizes >= k_thresh; keep[0] = False
        if keep.any(): out[s] = keep[lbl].astype(np.uint8)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores_h5', required=True)
    ap.add_argument('--gt', default='/project/detectanomaly/training/h5_strega/brats_tumor_gt.h5')
    ap.add_argument('--name', required=True)
    ap.add_argument('--out_json', required=True)
    ap.add_argument('--n_val', type=int, default=50)
    ap.add_argument('--areas', type=int, nargs='+', default=[0, 16, 64, 128, 256, 512, 1024])
    ap.add_argument('--clamp', type=float, default=0.2)
    ap.add_argument('--max_subj', type=int, default=0)
    args = ap.parse_args()

    print(f'PAPER-frame sweep on {args.name}: clamp={args.clamp}, areas={args.areas}', flush=True)

    vol_dice = {k: [] for k in args.areas}
    slice_dice = {k: {'all': [], 'S': [], 'M': [], 'L': []} for k in args.areas}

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

            raw256 = paper_threshold(score256, args.clamp)
            comps = label_sizes(raw256)

            slice_meta = [(s, int(gt[s].sum())) for s in range(D) if gt[s].sum() > 0]

            for a in args.areas:
                m256 = apply_area(comps, a, raw256.shape)
                m_nat = resize_mask_nearest(m256, h, w)
                vol_dice[a].append(dice(m_nat, gt))
                for (s, sz) in slice_meta:
                    d = dice(m_nat[s], gt[s])
                    slice_dice[a]['all'].append(d)
                    bkt = 'S' if sz <= 494 else ('M' if sz <= 2270 else 'L')
                    slice_dice[a][bkt].append(d)

            if (i + 1) % 50 == 0 or i + 1 == len(subj_keys):
                el = time.time() - t0
                eta = el / (i + 1) * (len(subj_keys) - i - 1)
                print(f'  [{i+1}/{len(subj_keys)}] {el:.1f}s ETA {eta:.1f}s', flush=True)

    val_idx = list(range(min(args.n_val, len(subj_keys))))
    test_idx = list(range(len(val_idx), len(subj_keys)))

    rows = []
    for a in args.areas:
        vd = np.array(vol_dice[a])
        sds = slice_dice[a]
        rows.append({
            'area': a,
            'vol_med_all':  float(np.median(vd)),
            'vol_mean_all': float(np.mean(vd)),
            'vol_med_val':  float(np.median(vd[val_idx]))  if val_idx  else float('nan'),
            'vol_med_test': float(np.median(vd[test_idx])) if test_idx else float('nan'),
            'vol_mean_test':float(np.mean(vd[test_idx]))   if test_idx else float('nan'),
            'slice_med_all':float(np.median(sds['all'])) if sds['all'] else float('nan'),
            'slice_med_S':  float(np.median(sds['S']))   if sds['S']   else float('nan'),
            'slice_med_M':  float(np.median(sds['M']))   if sds['M']   else float('nan'),
            'slice_med_L':  float(np.median(sds['L']))   if sds['L']   else float('nan'),
        })

    print(f'\n=== PAPER-FRAME area sweep (clamp={args.clamp}) ===')
    print(f'{"area":>5s} {"vol_med":>8s} {"vol_mean":>9s} {"val_med":>8s} {"test_med":>9s} {"test_mean":>10s} {"sl_med":>7s} {"sl_S":>7s} {"sl_M":>7s} {"sl_L":>7s}')
    for r in rows:
        print(f'{r["area"]:>5d} {r["vol_med_all"]:>8.4f} {r["vol_mean_all"]:>9.4f} {r["vol_med_val"]:>8.4f} {r["vol_med_test"]:>9.4f} {r["vol_mean_test"]:>10.4f} {r["slice_med_all"]:>7.4f} {r["slice_med_S"]:>7.4f} {r["slice_med_M"]:>7.4f} {r["slice_med_L"]:>7.4f}')

    chosen = max(rows, key=lambda r: r['vol_med_val'])
    paper = next((r for r in rows if r['area'] == 256), None)
    print(f'\nbest-on-val area = {chosen["area"]}  (val={chosen["vol_med_val"]:.4f})  →  test_med={chosen["vol_med_test"]:.4f}  test_mean={chosen["vol_mean_test"]:.4f}')
    if paper:
        print(f'paper area=256                              →  test_med={paper["vol_med_test"]:.4f}  test_mean={paper["vol_mean_test"]:.4f}')

    with open(args.out_json, 'w') as fp:
        json.dump({'name': args.name, 'clamp': args.clamp,
                   'n_val': len(val_idx), 'n_test': len(test_idx),
                   'chosen': chosen, 'paper': paper, 'all': rows}, fp, indent=2)
    print(f'wrote {args.out_json}')


if __name__ == '__main__':
    main()
