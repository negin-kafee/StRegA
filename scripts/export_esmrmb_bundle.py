"""Export bundle for ESMRMB 2026 abstract figures.

Per-volume Dice CSV + qualitative slice (anomaly map, binary mask, GT) for
each of the 10 StRegA configurations, on the fixed subject
BraTS20_Training_00149 (= h5 key '00049' under alphabetical sort of
BraTS_T1_seg/*_t1_seg.nii.gz).

For each config:
  per_volume_dice/strega_B<NN>_<config>.csv with columns
      subject_id, has_tumour, volume_dice, slice_dice_median

  qualitative/setB_BraTS_00149/B<NN>_<config>/
      slice062.npz                (anomaly_map, binary_pred)
      slice062_anomaly_heatmap.png
      slice062_pred_binary.png

The (optional) GT mask for the slice is written once at
  qualitative/setB_BraTS_00149/_shared/slice062_gt.png

Volume Dice convention: paper-faithful binary mask (clamp+Otsu+area-open+
brain-mask gating) in 256-frame, nearest-resized to native GT shape
(240x240xD), Dice = 2|A∩B|/(|A|+|B|). Subjects without any tumour are
emitted with NaN volume_dice and have_tumour=0.
"""
import argparse, os, sys
import numpy as np
import h5py
import torch
import torch.nn.functional as F
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

GT_H5 = '/project/detectanomaly/training/h5_strega/brats_tumor_gt.h5'
BRATS_RAW_DIR = '/project/detectanomaly/datasets/BraTS/raw'


def build_subject_index():
    """Map h5 key '00000'..'00345' -> BraTS subject id, matching the order
    used by scripts/rebuild_brats_t2_fast_h5.py: sorted(os.listdir(RAW_DIR))."""
    subs = sorted(os.listdir(BRATS_RAW_DIR))
    return {f'{i:05d}': s for i, s in enumerate(subs)}


SUBJECT_MAP = None  # filled in main()

CONFIGS = [
    ('B01', 'cfg1',  'results/paper_full/cfg1_mood_3t__T1.scores.h5',          'MOOD-3T->T1'),
    ('B02', 'cfg2',  'results/paper_full/cfg2_mood_ixi_3t__T1.scores.h5',      'MOOD+IXI-3T->T1'),
    ('B03', 'cfg3',  'results/paper_full/cfg3_mood_ixi_3t_15t__T1.scores.h5',  'MOOD+IXI-3T+1.5T->T1'),
    ('B04', 'cfg4',  'results/paper_full/cfg4_ixi_3t_t2__T2.scores.h5',        'IXI-3T-T2->T2'),
    ('B05', 'cfg5',  'results/paper_full/cfg5_ixi_15t_t2__T2.scores.h5',       'IXI-1.5T-T2->T2'),
    ('B06', 'cfg6',  'results/paper_full/cfg6_ixi_3t_15t_t2__T2.scores.h5',    'IXI-3T+1.5T-T2->T2'),
    ('B07', 'cfg7',  'results/paper_full/cfg7_mood_ixi_3t_t1t2__T2.scores.h5', 'MOOD+IXI-3T-T1T2->T2'),
    ('B08', 'cfg8',  'results/paper_full/cfg8_mood_ixi_3t_t1t2__T1.scores.h5', 'MOOD+IXI-3T-T1T2->T1'),
    ('B09', 'cfg9',  'results/paper_full/cfg9_mood_ixi_all_t1t2__T1.scores.h5','MOOD+IXI-all-T1T2->T1'),
    ('B10', 'cfg10', 'results/paper_full/cfg10_mood_ixi_all_t1t2__T2.scores.h5','MOOD+IXI-all-T1T2->T2'),
]


def resize_nearest(arr, h, w):
    """arr: (D,h0,w0) -> (D,h,w) uint8/float32 via nearest-neighbour."""
    t = torch.from_numpy(arr.astype(np.float32))[:, None]
    r = F.interpolate(t, size=(h, w), mode='nearest')
    return r[:, 0].numpy()


def resize_bilinear(arr, h, w):
    t = torch.from_numpy(arr.astype(np.float32))[:, None]
    r = F.interpolate(t, size=(h, w), mode='bilinear', align_corners=False)
    return r[:, 0].numpy()


def dice(a, b):
    a = a.astype(bool); b = b.astype(bool)
    s = a.sum() + b.sum()
    if s == 0:
        return float('nan')
    return float(2 * (a & b).sum() / s)


def load_gt(fg, key):
    """Return GT as (D, H, W) uint8 binary in native frame."""
    gt = fg[key][...]
    # Stored as (H, W, D) per build script -> move depth axis to front.
    if gt.shape[-1] < gt.shape[0]:
        gt = np.moveaxis(gt, -1, 0)
    return (gt > 0).astype(np.uint8)


def per_volume_csv(scores_h5, out_csv):
    rows = []
    with h5py.File(scores_h5, 'r') as fp, h5py.File(GT_H5, 'r') as fg:
        keys = sorted(set(fp.keys()) & set(fg.keys()))
        for k in keys:
            mask256 = fp[k]['mask'][...].astype(np.uint8)   # (D,256,256), 0/1
            gt = load_gt(fg, k)                             # (D,H,W) 0/1
            D = min(mask256.shape[0], gt.shape[0])
            mask256 = mask256[:D]; gt = gt[:D]
            h, w = gt.shape[1], gt.shape[2]
            mask_native = (resize_nearest(mask256, h, w) > 0.5).astype(np.uint8)
            has_tumour = int(gt.sum() > 0)
            vol_d = dice(mask_native, gt) if has_tumour else float('nan')
            sd = []
            for z in range(D):
                if gt[z].sum() > 0:
                    sd.append(dice(mask_native[z], gt[z]))
            slice_med = float(np.median(sd)) if sd else float('nan')
            subj = SUBJECT_MAP.get(k, f'h5_{k}') if SUBJECT_MAP else f'h5_{k}'
            rows.append((subj, has_tumour, vol_d, slice_med))
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['subject_id', 'has_tumour', 'volume_dice', 'slice_dice_median'])
        for r in rows:
            w.writerow([r[0], r[1],
                        f'{r[2]:.6f}' if r[2] == r[2] else 'nan',
                        f'{r[3]:.6f}' if r[3] == r[3] else 'nan'])


def qualitative_export(scores_h5, subj_key, slice_idx, out_dir,
                       write_gt=False, gt_out_dir=None):
    """Write per-slice npz + PNGs for one subject/slice."""
    os.makedirs(out_dir, exist_ok=True)
    with h5py.File(scores_h5, 'r') as fp, h5py.File(GT_H5, 'r') as fg:
        if subj_key not in fp or subj_key not in fg:
            print(f'  [skip] subj {subj_key} missing in one of the h5s', flush=True)
            return False
        score256 = fp[subj_key]['score'][...].astype(np.float32)   # (D,256,256)
        mask256 = fp[subj_key]['mask'][...].astype(np.uint8)        # (D,256,256)
        gt = load_gt(fg, subj_key)                                  # (D,H,W)
        D = min(score256.shape[0], gt.shape[0])
        score256 = score256[:D]; mask256 = mask256[:D]; gt = gt[:D]
        if slice_idx < 0 or slice_idx >= D:
            print(f'  [skip] slice {slice_idx} out of range D={D}', flush=True)
            return False
        h, w = gt.shape[1], gt.shape[2]
        # Resample score and mask to native frame for alignment with GT.
        score_native = resize_bilinear(score256[slice_idx:slice_idx+1], h, w)[0]
        mask_native = (resize_nearest(mask256[slice_idx:slice_idx+1], h, w)[0] > 0.5).astype(np.uint8)
        gt_slice = gt[slice_idx]

    tag = f'slice{slice_idx:03d}'
    np.savez(os.path.join(out_dir, f'{tag}.npz'),
             anomaly_map=score_native.astype(np.float32),
             binary_pred=mask_native.astype(np.uint8),
             gt_mask=gt_slice.astype(np.uint8),
             native_shape=np.array([h, w], dtype=np.int32),
             score_frame_shape=np.array(score256.shape, dtype=np.int32),
             slice_index=np.int32(slice_idx))

    # Heatmap PNG (continuous score, viridis, no axis).
    fig, ax = plt.subplots(figsize=(4, 4), dpi=120)
    ax.imshow(score_native, cmap='viridis', vmin=0.0, vmax=max(1e-6, float(score_native.max())))
    ax.axis('off')
    fig.tight_layout(pad=0)
    fig.savefig(os.path.join(out_dir, f'{tag}_anomaly_heatmap.png'),
                bbox_inches='tight', pad_inches=0)
    plt.close(fig)

    # Binary prediction PNG.
    fig, ax = plt.subplots(figsize=(4, 4), dpi=120)
    ax.imshow(mask_native, cmap='gray', vmin=0, vmax=1)
    ax.axis('off'); fig.tight_layout(pad=0)
    fig.savefig(os.path.join(out_dir, f'{tag}_pred_binary.png'),
                bbox_inches='tight', pad_inches=0)
    plt.close(fig)

    if write_gt and gt_out_dir is not None:
        os.makedirs(gt_out_dir, exist_ok=True)
        fig, ax = plt.subplots(figsize=(4, 4), dpi=120)
        ax.imshow(gt_slice, cmap='gray', vmin=0, vmax=1)
        ax.axis('off'); fig.tight_layout(pad=0)
        fig.savefig(os.path.join(gt_out_dir, f'{tag}_gt.png'),
                    bbox_inches='tight', pad_inches=0)
        plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', default='/project/detectanomaly/training/repos/StRegA')
    ap.add_argument('--out', required=True, help='Top-level export dir')
    ap.add_argument('--subj_key', default=None,
                    help='h5 key for the qualitative subject; default resolves '
                         'BraTS20_Training_00149 via sorted(listdir(raw))')
    ap.add_argument('--slice_idx', type=int, default=62,
                    help='Axial slice index in the 135-deep native frame')
    args = ap.parse_args()

    os.chdir(args.repo)
    global SUBJECT_MAP
    SUBJECT_MAP = build_subject_index()
    inv = {v: k for k, v in SUBJECT_MAP.items()}
    subj_key = args.subj_key or inv.get('BraTS20_Training_00149')
    if subj_key is None:
        sys.exit('Could not resolve subject key for BraTS20_Training_00149')
    print(f'Using subj_key={subj_key} (BraTS20_Training_00149), slice_idx={args.slice_idx}', flush=True)
    pv_dir = os.path.join(args.out, 'per_volume_dice')
    qual_root = os.path.join(args.out, 'qualitative', 'setB_BraTS_00149')
    shared_dir = os.path.join(qual_root, '_shared')
    os.makedirs(pv_dir, exist_ok=True)

    wrote_gt = False
    for row_id, cfg, scores_h5, desc in CONFIGS:
        if not os.path.exists(scores_h5):
            print(f'[{row_id} {cfg}] MISSING scores file {scores_h5}', flush=True)
            continue
        print(f'\n=== {row_id} {cfg} {desc} ===', flush=True)
        # Per-volume CSV
        csv_path = os.path.join(pv_dir, f'strega_{row_id}_{cfg}.csv')
        print(f'  per_volume -> {csv_path}', flush=True)
        per_volume_csv(scores_h5, csv_path)
        # Qualitative slice
        qual_dir = os.path.join(qual_root, f'{row_id}_{cfg}')
        print(f'  qualitative -> {qual_dir}', flush=True)
        ok = qualitative_export(scores_h5, subj_key, args.slice_idx,
                                qual_dir,
                                write_gt=(not wrote_gt),
                                gt_out_dir=shared_dir)
        if ok and not wrote_gt:
            wrote_gt = True

    print('\nDONE', flush=True)


if __name__ == '__main__':
    main()
