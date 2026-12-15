"""Full HF inference using Zimmerer ceVAE combiscore (residual * |dKL/dx|).

Replicates the pipeline of run_inference.py but replaces the per-pixel anomaly
score from r+ to r+ * |dKL/dx|, then applies the same Otsu + area_opening +
brain mask postprocessing. Saves anomaly masks, evaluates Dice vs GT.
"""
import sys, os, time, argparse
import numpy as np
import h5py
import nibabel as nib
import torch
from skimage import morphology, filters

sys.path.insert(0, '/project/detectanomaly/training/repos/StRegA')
os.chdir('/project/detectanomaly/training/repos/StRegA')

from inference import (load_h5_subjects, preprocess_volume_from_array,
                       load_model_from_huggingface, load_model_from_checkpoint)
from helpers import kl_loss_fn

ap = argparse.ArgumentParser()
ap.add_argument('--input', required=True)
ap.add_argument('--output', required=True)
ap.add_argument('--gt', default='/project/detectanomaly/training/h5_strega/brats_tumor_gt.h5')
ap.add_argument('--score', default='r_kl', choices=['r_kl','r_xkl','r_only','kl_only','xkl_only'])
ap.add_argument('--anomaly_threshold', type=float, default=0.2)
ap.add_argument('--area_threshold', type=int, default=256)
ap.add_argument('--no_otsu_clamp', action='store_true',
                help='Skip the >0.2 hard clamp before Otsu (let Otsu work on raw score)')
ap.add_argument('--threshold_mode', default='otsu',
                choices=['otsu', 'otsu_vol', 'percentile', 'fixed'],
                help='How to binarize the score map (otsu=per-slice; otsu_vol=per-volume)')
ap.add_argument('--percentile', type=float, default=99.0,
                help='Percentile cutoff for threshold_mode=percentile')
ap.add_argument('--fixed_threshold', type=float, default=0.2,
                help='Threshold for threshold_mode=fixed')
ap.add_argument('--label_permute', default='123',
                help='Permutation of FAST labels {1,2,3}, e.g. "321" maps 1->3,2->2,3->1. Default 123 (no change).')
ap.add_argument('--checkpoint', default=None,
                help='Path to local .pth.tar checkpoint. If unset, loads HF model.')
ap.add_argument('--fmap_sizes', type=int, nargs='+', default=[64,128,256],
                help='Encoder feature map sizes for local checkpoint (paperarch=64 128 256, HF=16 64 256 1024)')
ap.add_argument('--z_dim', type=int, default=256,
                help='Latent dim for local checkpoint (paperarch=256, HF=1024)')
ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--resize_mode', default='croppad', choices=['croppad','bilinear'],
                help='How to bring inputs to 256x256: croppad (legacy) or bilinear (paper Sec 3.2.1)')
ap.add_argument('--norm_stats', default=None,
                help='Path to norm_stats JSON (mean/std). If set, use dataset-wide z-score normalization '
                     '(matching v3 trainer) instead of per-slice min-max.')
ap.add_argument('--eval_native', action='store_true',
                help='Resize prediction back to native (GT) frame before Dice (paper-faithful).')
ap.add_argument('--scores_h5', default=None,
                help='If set, save per-subject continuous score (D,256,256 fp16) and binary mask to this h5')
args = ap.parse_args()

os.makedirs(args.output, exist_ok=True)

device = torch.device('cuda:0')
if args.checkpoint:
    print(f'Loading local checkpoint: {args.checkpoint}  fmap={args.fmap_sizes}  z={args.z_dim}')
    model = load_model_from_checkpoint(args.checkpoint, device,
                                       fmap_sizes=tuple(args.fmap_sizes), z_dim=args.z_dim)
else:
    model = load_model_from_huggingface(device)
model.eval()


def per_slice_norm(v):
    flat = v.view(v.shape[0],1,-1)
    mn = flat.min(2,keepdim=True).values
    mx = flat.max(2,keepdim=True).values
    valid = mx!=0
    norm = torch.where(valid, (flat-mn)/torch.where(valid,mx,torch.ones_like(mx)), flat).view(v.shape)
    return torch.nan_to_num(norm, nan=0.0)


NORM_MEAN = None
NORM_STD = None
if args.norm_stats is not None:
    import json as _json
    with open(args.norm_stats) as _fp:
        _stats = _json.load(_fp)
    NORM_MEAN = float(_stats['mean'])
    NORM_STD = float(_stats['std'])
    print(f'z-score norm: mean={NORM_MEAN:.4f} std={NORM_STD:.4f} (from {args.norm_stats})', flush=True)


def zscore_norm(v):
    return (v - NORM_MEAN) / max(NORM_STD, 1e-8)


def dice(pred_b, gt_b):
    p = pred_b.astype(bool); g = gt_b.astype(bool)
    inter = (p & g).sum()
    s = p.sum() + g.sum()
    if s == 0: return 1.0
    return 2.0 * inter / s


def crop_pad_gt_to_256(gt):
    if gt.shape[-1] < gt.shape[0]:
        gt = np.moveaxis(gt, -1, 0)
    D, h, w = gt.shape
    out = np.zeros((D,256,256), dtype=gt.dtype)
    dh=(256-h)//2; dw=(256-w)//2
    out[:, dh:dh+h, dw:dw+w] = gt
    return out


def resize_vol_bilinear_to_256(vol):
    """Bilinear-resize an integer-label segmentation volume to 256x256 in-plane.
    For multi-class label maps, we resize each binary class independently with
    bilinear interpolation (paper Sec 3.2.1) then re-binarize, which preserves
    smooth class boundaries the way a continuous bilinear resize would on the
    one-hot encoding. Volume axis is preserved unchanged.
    """
    import torch.nn.functional as F
    if vol.shape[-1] < vol.shape[0]:
        vol = np.moveaxis(vol, -1, 0)
    D, h, w = vol.shape
    if (h, w) == (256, 256):
        return vol.astype(np.float32), (D, h, w)
    # Resize per-class with bilinear, then arg-max recombine
    classes = sorted([int(c) for c in np.unique(vol) if int(c) != 0])
    if not classes:
        out = np.zeros((D, 256, 256), dtype=np.float32)
        return out, (D, h, w)
    bg = (vol == 0).astype(np.float32)
    stacks = [bg]
    for c in classes:
        stacks.append((vol == c).astype(np.float32))
    arr = np.stack(stacks, axis=1)  # (D, C, h, w)
    t = torch.from_numpy(arr)
    t_resized = F.interpolate(t, size=(256, 256), mode='bilinear', align_corners=False)
    cls_idx = t_resized.argmax(dim=1).numpy()  # (D, 256, 256), values 0..len(classes)
    # Map back to original class values
    out = np.zeros((D, 256, 256), dtype=np.float32)
    for i, c in enumerate(classes, start=1):
        out[cls_idx == i] = c
    return out, (D, h, w)


def resize_gt_nearest_to_256(gt):
    """Nearest-neighbor resize a binary GT to 256x256 in-plane."""
    import torch.nn.functional as F
    if gt.shape[-1] < gt.shape[0]:
        gt = np.moveaxis(gt, -1, 0)
    D, h, w = gt.shape
    if (h, w) == (256, 256):
        return gt.astype(np.float32)
    t = torch.from_numpy(gt.astype(np.float32))[:, None]  # (D,1,h,w)
    t_r = F.interpolate(t, size=(256, 256), mode='nearest')
    return t_r[:, 0].numpy()


# Load GT once
gt_h5 = h5py.File(args.gt, 'r', swmr=True)

dice_scores = []
t0 = time.time()
n = 0

with h5py.File(args.input, 'r', swmr=True) as f:
    keys = sorted([k for k in f.keys() if not k.startswith('_')])

if args.limit:
    keys = keys[:args.limit]

for k in keys:
    n += 1
    with h5py.File(args.input, 'r', swmr=True) as f:
        vol = f[k][...]
    # Optional FAST label permutation: assumes integer labels in {0,1,2,3}
    if args.label_permute != '123':
        perm = args.label_permute  # e.g. '321'
        assert len(perm) == 3 and set(perm) == {'1','2','3'}, f'bad permute {perm}'
        m1 = (vol == 1); m2 = (vol == 2); m3 = (vol == 3)
        vol = vol.copy()
        vol[m1] = int(perm[0])
        vol[m2] = int(perm[1])
        vol[m3] = int(perm[2])
    if args.resize_mode == 'bilinear':
        vol_r, original_shape = resize_vol_bilinear_to_256(vol)
        # Build (D,1,256,256) tensor directly, skipping CropOrPad
        v = torch.from_numpy(vol_r).unsqueeze(1).float()
    else:
        v, original_shape = preprocess_volume_from_array(vol)
    v_dev = v.to(device)
    if args.norm_stats is not None:
        # Brain mask from raw input (before normalization); inference normalization matches v3 training
        brain_mask_raw = (v_dev > 0).cpu().numpy()  # (D,1,H,W) bool
        x = zscore_norm(v_dev)
    else:
        brain_mask_raw = None
        x = per_slice_norm(v_dev)
    x.requires_grad_(True)
    recon, z_dist = model(x)
    recon = recon.float()

    if args.score in ('r_only',):
        # no need for grad
        x_det = x.detach()
        diff = (recon.detach() - x_det).cpu().numpy()
        score = np.clip(diff, 0, None)
    else:
        kl = kl_loss_fn(z_dist, sum_samples=False, sumdim=(1,))
        kl_sum = kl.sum()
        grad_x, = torch.autograd.grad(kl_sum, x, retain_graph=False, create_graph=False)
        x_det = x.detach()
        recon_det = recon.detach()
        grad_det = grad_x.detach()
        diff = (recon_det - x_det).cpu().numpy()
        x_np = x_det.cpu().numpy()
        g_np = grad_det.cpu().numpy()
        pos = np.clip(diff, 0, None)
        if args.score == 'r_kl':
            score = pos * np.abs(g_np)
        elif args.score == 'r_xkl':
            score = pos * np.abs(x_np * g_np)
        elif args.score == 'kl_only':
            score = np.abs(g_np)
        elif args.score == 'xkl_only':
            score = np.abs(x_np * g_np)

    # Postproc
    norm_np = x.detach().cpu().numpy()  # for brain mask (per-slice min-max path)
    if brain_mask_raw is not None:
        # Use raw-input brain mask under z-score normalization
        bm_source = brain_mask_raw
    else:
        bm_source = norm_np > 0
    s = score.copy()
    if not args.no_otsu_clamp:
        # apply paper's >thr hard-clamp (squashes top values to 1)
        s_thr = s.copy()
        s_thr[s_thr > args.anomaly_threshold] = 1
        otsu_input = s_thr
    else:
        otsu_input = s
    # Restrict thresholding to in-brain voxels so Otsu/percentile aren't dominated by zeros
    bm_full = bm_source
    if args.threshold_mode == 'otsu':
        # PER-SLICE Otsu, matching paper's inference.py
        thr = np.zeros_like(otsu_input, dtype=bool)
        for i in range(otsu_input.shape[0]):
            slc = otsu_input[i, 0]
            if slc.max() > 0:
                try:
                    val = filters.threshold_otsu(slc)
                    thr[i, 0] = slc > val
                except Exception:
                    thr[i, 0] = slc > 0
    elif args.threshold_mode == 'otsu_vol':
        if otsu_input.max() > 0:
            try:
                vals_in_brain = otsu_input[bm_full]
                if vals_in_brain.size > 0 and vals_in_brain.max() > vals_in_brain.min():
                    val = filters.threshold_otsu(vals_in_brain)
                    thr = otsu_input > val
                else:
                    thr = otsu_input > 0
            except Exception:
                thr = otsu_input > 0
        else:
            thr = otsu_input > 0
    elif args.threshold_mode == 'percentile':
        vals_in_brain = otsu_input[bm_full]
        if vals_in_brain.size > 0:
            val = float(np.percentile(vals_in_brain, args.percentile))
            thr = otsu_input > val
        else:
            thr = otsu_input > 0
    else:  # fixed
        thr = otsu_input > args.fixed_threshold
    thr = thr.astype(bool)
    final = np.zeros_like(thr, dtype=bool)
    for i in range(thr.shape[0]):
        final[i,0] = morphology.area_opening(thr[i,0], area_threshold=args.area_threshold)
    bm = bm_source
    final[~bm] = 0

    # Evaluate against GT (resample / pad to match input frame)
    if k in gt_h5:
        gt = gt_h5[k][...]
        if args.eval_native:
            # Move GT to (D, h, w) with axial-first
            if gt.shape[-1] < gt.shape[0]:
                gt_native = np.moveaxis(gt, -1, 0)
            else:
                gt_native = gt
            D_native, h_native, w_native = gt_native.shape
            # Resize prediction (D,1,256,256) -> (D,1,h_native,w_native) with nearest
            import torch.nn.functional as F
            pred_t = torch.from_numpy(final.astype(np.float32))  # (D,1,256,256)
            D_pred = pred_t.shape[0]
            D_min = min(D_pred, D_native)
            pred_t = pred_t[:D_min]
            pred_native = F.interpolate(pred_t, size=(h_native, w_native), mode='nearest').numpy() > 0.5
            gt_b = (gt_native[:D_min] > 0)
            d = dice(pred_native[:, 0], gt_b)
            dice_scores.append(d)
        else:
            if args.resize_mode == 'bilinear':
                gt_b = resize_gt_nearest_to_256(gt) > 0
            else:
                gt_b = crop_pad_gt_to_256(gt) > 0
            D = min(final.shape[0], gt_b.shape[0])
            d = dice(final[:D,0], gt_b[:D])
            dice_scores.append(d)
    else:
        d = float('nan')

    # Save mask in 256 frame (axial last for compatibility)
    final_save = final.squeeze(1).astype(np.float32)
    final_save = np.moveaxis(final_save, 0, 2)
    nib.save(nib.Nifti1Image(final_save, np.eye(4)),
             os.path.join(args.output, f'{k}_anomaly_mask.nii.gz'))

    # Save FINAL binary mask in NATIVE GT frame as uint8 .nii.gz (post-hoc metric source)
    if k in gt_h5:
        import torch.nn.functional as _F
        gt_for_shape = gt_h5[k][...]
        if gt_for_shape.shape[-1] < gt_for_shape.shape[0]:
            gt_for_shape = np.moveaxis(gt_for_shape, -1, 0)
        Dn, hn, wn = gt_for_shape.shape
        D_pred = final.shape[0]
        D_min = min(D_pred, Dn)
        pred_t = torch.from_numpy(final[:D_min].astype(np.float32))  # (D,1,256,256)
        pred_native = (_F.interpolate(pred_t, size=(hn, wn), mode='nearest')[:, 0].numpy() > 0.5).astype(np.uint8)
        # Axial-last for nifti convention
        pred_native_save = np.moveaxis(pred_native, 0, 2)
        nib.save(nib.Nifti1Image(pred_native_save, np.eye(4)),
                 os.path.join(args.output, f'{k}_pred_native.nii.gz'))

    # Optionally also dump continuous score + binary mask to a per-config h5
    if args.scores_h5 is not None:
        with h5py.File(args.scores_h5, 'a') as fout:
            grp = fout.require_group(str(k))
            for key in ('score','mask'):
                if key in grp: del grp[key]
            # score: continuous, positive-clipped residual in 256 frame (D, 256, 256) fp16
            grp.create_dataset('score', data=score.squeeze(1).astype(np.float16), compression='gzip', compression_opts=4)
            # mask: binary final mask in 256 frame (D, 256, 256) uint8
            grp.create_dataset('mask',  data=final.squeeze(1).astype(np.uint8),  compression='gzip', compression_opts=4)

    if n % 25 == 0 or n <= 5:
        elapsed = time.time() - t0
        print(f'  [{n}/{len(keys)}] {k} dice={d:.4f}  rolling_mean={np.nanmean(dice_scores):.4f}  elapsed={elapsed:.0f}s')

gt_h5.close()
arr = np.array(dice_scores)
print(f'\n=== {args.input} score={args.score} no_clamp={args.no_otsu_clamp} ===')
print(f'N={len(arr)}  Dice mean={arr.mean():.4f}  std={arr.std():.4f}  median={np.median(arr):.4f}')
