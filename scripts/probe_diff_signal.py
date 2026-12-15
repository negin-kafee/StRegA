"""Probe HF model directly on subject 00050 with the (correct) brats_t2_fast.h5
where tumor voxels are labeled as class 1 (rare). Check whether the raw diff
map contains tumor signal that postprocessing then erases.
"""
import sys, os, numpy as np, h5py, torch, hashlib
sys.path.insert(0, '/project/detectanomaly/training/repos/StRegA')
os.chdir('/project/detectanomaly/training/repos/StRegA')

from inference import (load_h5_subjects, preprocess_volume_from_array,
                       detect_anomalies_wrapped, load_model_from_huggingface)
from torch.cuda.amp import autocast

device = torch.device('cuda:0')
model = load_model_from_huggingface(device)

H='/project/detectanomaly/training/h5_strega'

for path, tag in [(f'{H}/brats_t2_fast.h5','t2_fast'),
                  (f'{H}/brats_t2_seg.h5','t2_seg'),
                  (f'{H}/brats_t1_fast.h5','t1_fast'),
                  (f'{H}/brats_t1_seg.h5','t1_seg')]:
    print(f'\n========== {tag}  ({path}) ==========')
    for k, vol in load_h5_subjects(path, None, [50]):
        u,c=np.unique(vol,return_counts=True)
        print(f' input vol shape={vol.shape}  uniq={list(zip(u.tolist(),c.tolist()))}')
        v, _ = preprocess_volume_from_array(vol)  # (D,1,256,256) float
        v_dev = v.to(device)
        # per-slice min-max
        flat = v_dev.view(v_dev.shape[0],1,-1)
        mn = flat.min(2,keepdim=True).values
        mx = flat.max(2,keepdim=True).values
        valid = mx!=0
        norm = torch.where(valid, (flat-mn)/torch.where(valid,mx,torch.ones_like(mx)), flat).view(v_dev.shape)
        norm = torch.nan_to_num(norm, nan=0.0)
        with torch.no_grad(), autocast():
            recon, _ = model(norm)
        recon = recon.float()
        diff = (recon - norm).cpu().numpy()  # (D,1,256,256)
        norm_np = norm.cpu().numpy()
        # load gt and crop to 256
        with h5py.File(f'{H}/brats_tumor_gt.h5','r',swmr=True) as gf:
            gt=gf[k][...]
        # gt was (240,240,135), preproc moves smallest axis to first then CropOrPad to (D,256,256)
        # Apply same pipeline to GT to align
        if gt.shape[-1] < gt.shape[0]:  # already z last, smallest
            gt = np.moveaxis(gt, -1, 0)
        # CropOrPad on (D,240,240) -> (D,256,256) center pad
        D = gt.shape[0]
        gt_pad = np.zeros((D,256,256),dtype=gt.dtype)
        h,w = gt.shape[1], gt.shape[2]
        dh = (256-h)//2
        dw = (256-w)//2
        gt_pad[:, dh:dh+h, dw:dw+w] = gt
        gt_b = (gt_pad>0)  # (D,256,256)
        # Match D
        D2 = min(diff.shape[0], gt_b.shape[0])
        diff_d = diff[:D2,0,:,:]; gt_d = gt_b[:D2]; norm_d = norm_np[:D2,0,:,:]
        print(f' diff stats overall: mean={diff_d.mean():.5f}  mean|d|={np.abs(diff_d).mean():.5f}  min={diff_d.min():.3f}  max={diff_d.max():.3f}')
        print(f' diff INSIDE tumor : mean={diff_d[gt_d].mean():.5f}  mean|d|={np.abs(diff_d[gt_d]).mean():.5f}')
        print(f' diff OUTSIDE tumor (brain only): ', end='')
        bm = norm_d>0
        outside = bm & (~gt_d)
        print(f'mean={diff_d[outside].mean():.5f}  mean|d|={np.abs(diff_d[outside]).mean():.5f}')
        # Recon-input residual (positive only)
        pos = diff_d.copy(); pos[pos<0]=0
        print(f' positive-residual mean inside tumor = {pos[gt_d].mean():.5f}  vs outside-brain = {pos[outside].mean():.5f}  ratio={pos[gt_d].mean()/max(pos[outside].mean(),1e-9):.2f}')
        # If positive-residual ratio inside/outside is large, model HAS signal.
        # Pre-Otsu fraction above 0.2 thr inside vs outside:
        thr = 0.2
        in_above = (pos[gt_d]>thr).mean()
        out_above = (pos[outside]>thr).mean()
        print(f' fraction>{thr}: tumor={in_above:.4f}  outside={out_above:.4f}  ratio={in_above/max(out_above,1e-9):.2f}')
