"""Test Zimmerer ceVAE-style gradient-based anomaly score.

For each input variant, compute:
  - residual r(x)         = recon - x  (positive part)
  - KL gradient g(x)      = | x * dKL/dx |  (or | dKL/dx |)
  - combined score        = r(x) * g(x)  (Zimmerer's combiscore)

For each, report mean inside-tumor / outside-tumor (brain-only) ratio.
If gradient term boosts the ratio significantly above the residual-only
baseline (~1.6x for t2_fast), this is the missing ingredient.
"""
import sys, os, numpy as np, h5py, torch
sys.path.insert(0, '/project/detectanomaly/training/repos/StRegA')
os.chdir('/project/detectanomaly/training/repos/StRegA')

from inference import (load_h5_subjects, preprocess_volume_from_array,
                       load_model_from_huggingface)
from helpers import kl_loss_fn

device = torch.device('cuda:0')
model = load_model_from_huggingface(device)
model.eval()

H='/project/detectanomaly/training/h5_strega'

def per_slice_norm(v):
    flat = v.view(v.shape[0],1,-1)
    mn = flat.min(2,keepdim=True).values
    mx = flat.max(2,keepdim=True).values
    valid = mx!=0
    norm = torch.where(valid, (flat-mn)/torch.where(valid,mx,torch.ones_like(mx)), flat).view(v.shape)
    return torch.nan_to_num(norm, nan=0.0)


def crop_pad_gt(gt):
    if gt.shape[-1] < gt.shape[0]:
        gt = np.moveaxis(gt, -1, 0)
    D,h,w = gt.shape
    out = np.zeros((D,256,256), dtype=gt.dtype)
    dh=(256-h)//2; dw=(256-w)//2
    out[:, dh:dh+h, dw:dw+w] = gt
    return out


def stat(arr_in, mask_in, mask_out):
    inside = arr_in[mask_in]
    outside = arr_in[mask_out]
    return inside.mean(), outside.mean(), inside.mean()/max(outside.mean(),1e-9)


for path, tag in [(f'{H}/brats_t2_fast.h5','t2_fast'),
                  (f'{H}/brats_t2_seg.h5','t2_seg'),
                  (f'{H}/brats_t1_fast.h5','t1_fast'),
                  (f'{H}/brats_t1_seg.h5','t1_seg')]:
    print(f'\n========== {tag} ==========')
    for k, vol in load_h5_subjects(path, None, [50]):
        v, _ = preprocess_volume_from_array(vol)
        v_dev = v.to(device)
        x = per_slice_norm(v_dev)
        x.requires_grad_(True)
        # forward (NO autocast, NO no_grad)
        recon, z_dist = model(x)
        recon = recon.float()
        # KL
        kl = kl_loss_fn(z_dist, sum_samples=False, sumdim=(1,))  # per-sample
        # We need dKL/dx per-pixel: sum kl, backward
        kl_sum = kl.sum()
        grad_x, = torch.autograd.grad(kl_sum, x, retain_graph=False, create_graph=False)
        # detach
        x_det = x.detach()
        recon_det = recon.detach()
        grad_det = grad_x.detach()
        diff = (recon_det - x_det).cpu().numpy()  # (D,1,H,W)
        x_np = x_det.cpu().numpy()
        g_np = grad_det.cpu().numpy()
        # combined: positive residual * |x * dKL/dx|
        pos = diff.copy(); pos[pos<0]=0
        abs_grad = np.abs(g_np)
        x_abs_grad = np.abs(x_np * g_np)
        combi_g  = pos * abs_grad
        combi_xg = pos * x_abs_grad
        # GT
        with h5py.File(f'{H}/brats_tumor_gt.h5','r',swmr=True) as gf: gt = gf[k][...]
        gt_aligned = crop_pad_gt(gt)
        D = min(diff.shape[0], gt_aligned.shape[0])
        gt_b = gt_aligned[:D] > 0
        bm = x_np[:D,0,:,:] > 0
        outside = bm & (~gt_b)
        # truncate per-pixel score arrays to D
        pos = pos[:D]; abs_grad = abs_grad[:D]; x_abs_grad = x_abs_grad[:D]
        combi_g = combi_g[:D]; combi_xg = combi_xg[:D]
        # squeeze channel dim from arrays (D,1,H,W) -> (D,H,W)
        for name, arr in [('residual r+', pos[:,0]),
                          ('|dKL/dx|', abs_grad[:,0]),
                          ('|x*dKL/dx|', x_abs_grad[:,0]),
                          ('r+ * |dKL/dx|', combi_g[:,0]),
                          ('r+ * |x*dKL/dx|', combi_xg[:,0])]:
            mi, mo, ratio = stat(arr, gt_b, outside)
            print(f' {name:<22} inside={mi:.5g}  outside={mo:.5g}  ratio={ratio:.2f}')
