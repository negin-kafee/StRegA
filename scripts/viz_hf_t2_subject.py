"""Visualize HF master ckpt behaviour on a known-tumor BraTS T2 subject.

Pulls input volume, GT mask, model recon and diff map for subject 00050,
picks ~6 axial slices spanning the tumor extent, and dumps a PNG per slice
showing input | recon | |diff| | gt-mask | predicted-mask side by side.

Run: python scripts/viz_hf_t2_subject.py [subject_id]
"""
import os
import sys
import numpy as np
import h5py
import nibabel as nib
import matplotlib.pyplot as plt

ROOT = '/project/detectanomaly/training/repos/StRegA'
H5DIR = '/project/detectanomaly/training/h5_strega'

subj = sys.argv[1] if len(sys.argv) > 1 else '00050'
out_dir = os.path.join(ROOT, 'results', 'hf_viz', subj)
os.makedirs(out_dir, exist_ok=True)

# Load inputs (continuous + fast)
with h5py.File(f'{H5DIR}/brats_raw.h5', 'r', swmr=True) as f:
    raw = f[subj][...]
with h5py.File(f'{H5DIR}/brats_t2_fast.h5', 'r', swmr=True) as f:
    fast = f[subj][...]
with h5py.File(f'{H5DIR}/brats_tumor_gt.h5', 'r', swmr=True) as f:
    gt = f[subj][...]

# Load HF outputs (computed on FAST input, correct ordering, May 6)
recon_dir = f'{ROOT}/results/hf_audit/hf_t2_fast_inverted'
recon = nib.load(f'{recon_dir}/{subj}_reconstruction.nii.gz').get_fdata()
diff = nib.load(f'{recon_dir}/{subj}_diff_map.nii.gz').get_fdata()
mask = nib.load(f'{recon_dir}/{subj}_anomaly_mask.nii.gz').get_fdata()

print(f'shapes: raw={raw.shape}  fast={fast.shape}  gt={gt.shape}  recon={recon.shape}')


def to_axial(v):
    # Move smallest axis (slice axis) to last if needed, then take last axis as Z
    if v.ndim == 3:
        smallest = int(np.argmin(v.shape))
        if smallest != 2:
            v = np.moveaxis(v, smallest, 2)
    return v


raw = to_axial(raw)
fast = to_axial(fast)
gt = to_axial(gt)

# recon/diff/mask saved as (256,256,135) — already axial-last
# crop fast/raw/gt to 256x256 by center crop / pad to match recon spatial dims
def center_crop_or_pad(a, target=256):
    h, w = a.shape[0], a.shape[1]
    out = np.zeros((target, target, a.shape[2]), dtype=a.dtype)
    # crop or pad symmetrically
    sh, sw = (h - target) // 2 if h > target else 0, (w - target) // 2 if w > target else 0
    dh, dw = (target - h) // 2 if h < target else 0, (target - w) // 2 if w < target else 0
    src_h = slice(max(0, sh), max(0, sh) + min(h, target))
    src_w = slice(max(0, sw), max(0, sw) + min(w, target))
    dst_h = slice(dh, dh + min(h, target))
    dst_w = slice(dw, dw + min(w, target))
    out[dst_h, dst_w, :] = a[src_h, src_w, :]
    return out


fast_c = center_crop_or_pad(fast)
raw_c = center_crop_or_pad(raw)
gt_c = center_crop_or_pad(gt)

# Match Z by min length
Z = min(fast_c.shape[2], recon.shape[2], gt_c.shape[2])
fast_c, raw_c, gt_c = fast_c[..., :Z], raw_c[..., :Z], gt_c[..., :Z]
recon, diff, mask = recon[..., :Z], diff[..., :Z], mask[..., :Z]

# Find tumor-bearing slices
tumor_per_slice = (gt_c > 0).reshape(-1, Z).sum(axis=0)
tumor_slices = np.where(tumor_per_slice > 50)[0]
print(f'tumor in {len(tumor_slices)} slices, range {tumor_slices.min() if len(tumor_slices) else "-"}..{tumor_slices.max() if len(tumor_slices) else "-"}')
if len(tumor_slices) == 0:
    tumor_slices = np.arange(Z // 4, 3 * Z // 4, max(1, Z // 8))
else:
    # pick 6 slices evenly from tumor range
    idx = np.linspace(0, len(tumor_slices) - 1, 6).astype(int)
    tumor_slices = tumor_slices[idx]

# Per-slice HF normalization for plotting input as model saw it
def norm01(s):
    s = s.astype(np.float32)
    mn, mx = float(s.min()), float(s.max())
    return (s - mn) / max(mx - mn, 1e-8)


# Stats
print(f'recon: min={recon.min():.3f} max={recon.max():.3f} mean={recon.mean():.4f}')
print(f'diff:  min={diff.min():.3f} max={diff.max():.3f} mean={diff.mean():.4f} mean|diff|={np.abs(diff).mean():.4f}')
print(f'mask sum={int(mask.sum())}  gt sum={int((gt_c>0).sum())}')

# Plot
nrow = len(tumor_slices)
fig, axes = plt.subplots(nrow, 6, figsize=(18, 3 * nrow))
if nrow == 1:
    axes = axes[None, :]
for r, z in enumerate(tumor_slices):
    inp_norm = norm01(fast_c[..., z])
    rc = recon[..., z]
    df = diff[..., z]
    panels = [
        (raw_c[..., z], 'raw T2', 'gray'),
        (fast_c[..., z], 'FAST input', 'gray'),
        (rc, 'HF recon', 'gray'),
        (df, 'recon-input diff', 'seismic'),
        (gt_c[..., z] > 0, f'GT (n={int((gt_c[...,z]>0).sum())})', 'Reds'),
        (mask[..., z] > 0, f'pred (n={int((mask[...,z]>0).sum())})', 'Blues'),
    ]
    for c, (img, title, cmap) in enumerate(panels):
        ax = axes[r, c]
        if cmap == 'seismic':
            v = max(abs(float(img.min())), abs(float(img.max())), 1e-6)
            ax.imshow(np.rot90(img), cmap=cmap, vmin=-v, vmax=v)
        else:
            ax.imshow(np.rot90(img), cmap=cmap)
        if r == 0:
            ax.set_title(title, fontsize=10)
        ax.set_ylabel(f'z={z}' if c == 0 else '')
        ax.set_xticks([]); ax.set_yticks([])

plt.suptitle(f'BraTS T2 subject {subj}  —  HF master checkpoint  (Dice on this subject)', y=1.0)
plt.tight_layout()
out_png = os.path.join(out_dir, f'{subj}_overview.png')
plt.savefig(out_png, dpi=110, bbox_inches='tight')
print(f'wrote {out_png}')

# Per-subject Dice
g = (gt_c > 0).astype(np.uint8)
p = (mask > 0).astype(np.uint8)
inter = int((g & p).sum())
dice = 2 * inter / max(int(g.sum()) + int(p.sum()), 1)
print(f'Dice(subj {subj}) = {dice:.4f}  (gt={int(g.sum())}, pred={int(p.sum())}, inter={inter})')
