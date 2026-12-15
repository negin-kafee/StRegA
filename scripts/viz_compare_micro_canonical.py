"""Compare reconstruction quality: micro_ref (2ep ref recipe) vs canonical (100ep)."""
import os, numpy as np, nibabel as nib, h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CANON = "results/fast/mood_3t_brats_t1"
MICRO = "results/micro_ref/mood_3t_ep5_brats_t1_50subj"
GT_H5 = "/project/detectanomaly/training/h5_strega/brats_tumor_gt.h5"
INP_H5 = "/project/detectanomaly/training/h5_strega/brats_t1_fast.h5"
OUT = "results/micro_ref/viz_compare.png"

# Pick subjects with the largest GT among the first 10
with h5py.File(GT_H5, "r") as f:
    keys = sorted(f.keys())[:50]
    gts = {k: int(f[k][...].sum()) for k in keys}
top = sorted(gts, key=gts.get, reverse=True)[:3]
print("top GT subjects:", [(k, gts[k]) for k in top])

fig, axes = plt.subplots(len(top), 5, figsize=(20, 4 * len(top)))
if len(top) == 1: axes = axes[None, :]

for row, sid in enumerate(top):
    with h5py.File(INP_H5, "r") as f:
        inp = np.asarray(f[sid][...]).astype(np.float32)  # categorical {0..3}
    with h5py.File(GT_H5, "r") as f:
        gt = np.asarray(f[sid][...]).astype(np.float32)

    rec_c = nib.load(os.path.join(CANON, f"{sid}_reconstruction.nii.gz")).get_fdata()
    rec_m = nib.load(os.path.join(MICRO, f"{sid}_reconstruction.nii.gz")).get_fdata()

    # H5 stores (D, H, W). Nibabel returns (H, W, D). Move depth to axis 0.
    if rec_c.shape[0] == rec_c.shape[1] and rec_c.shape[2] != rec_c.shape[0]:
        rec_c = np.transpose(rec_c, (2, 0, 1))
        rec_m = np.transpose(rec_m, (2, 0, 1))
    print(f"  shapes  inp={inp.shape}  gt={gt.shape}  rec_c={rec_c.shape}  rec_m={rec_m.shape}")

    # Resize input/GT slices to 256x256 to match recon.
    from skimage.transform import resize as _rsz
    def to_model_shape(x, target=256):
        if x.shape[-1] != target or x.shape[-2] != target:
            out = np.zeros((x.shape[0], target, target), dtype=x.dtype)
            for i in range(x.shape[0]):
                out[i] = _rsz(x[i], (target, target), order=0, preserve_range=True, anti_aliasing=False)
            return out
        return x
    inp = to_model_shape(inp)
    gt  = to_model_shape(gt)

    # Best slice = max GT
    s = int(np.argmax(gt.sum(axis=tuple(range(1, gt.ndim)))))

    inp_s = inp[s] if inp.ndim == 3 else inp[s, 0]
    gt_s  = gt[s]  if gt.ndim  == 3 else gt[s, 0]
    rc_s  = rec_c[s] if rec_c.ndim == 3 else rec_c[s, 0]
    rm_s  = rec_m[s] if rec_m.ndim == 3 else rec_m[s, 0]

    # Input is categorical {0,1,2,3}; model normalizes per-slice (x-min)/max -> [0,1]
    # so reconstructions live in [0,1]. Display canonical scale.
    axes[row, 0].imshow(inp_s, cmap="gray"); axes[row, 0].set_title(f"{sid} input (FAST seg)")
    axes[row, 1].imshow(rc_s,  cmap="gray", vmin=0, vmax=1); axes[row, 1].set_title(f"recon CANONICAL 100ep\nstd={rc_s.std():.3f}")
    axes[row, 2].imshow(rm_s,  cmap="gray", vmin=0, vmax=1); axes[row, 2].set_title(f"recon MICRO_REF 2ep\nstd={rm_s.std():.3f}")
    diff_c = (inp_s/3.0) - rc_s
    diff_m = (inp_s/3.0) - rm_s
    axes[row, 3].imshow(diff_c, cmap="seismic", vmin=-0.5, vmax=0.5); axes[row, 3].set_title("input/3 - recon CANON")
    axes[row, 4].imshow(diff_m, cmap="seismic", vmin=-0.5, vmax=0.5); axes[row, 4].set_title("input/3 - recon MICRO")
    for j in range(5): axes[row, j].axis("off")

    # Stats
    brain = inp_s > 0
    gt_b = gt_s > 0.5
    out = brain & ~gt_b
    print(f"\n[{sid}] slice {s}  GT vox in slice = {int(gt_b.sum())}")
    print(f"  CANON: recon range [{rc_s.min():.3f}, {rc_s.max():.3f}]  std={rc_s.std():.3f}")
    print(f"         |input/3 - recon| in brain: mean={np.abs(diff_c[brain]).mean():.4f}")
    print(f"         (input/3 - recon) inside GT: {diff_c[gt_b].mean():+.4f}   outside: {diff_c[out].mean():+.4f}")
    print(f"  MICRO: recon range [{rm_s.min():.3f}, {rm_s.max():.3f}]  std={rm_s.std():.3f}")
    print(f"         |input/3 - recon| in brain: mean={np.abs(diff_m[brain]).mean():.4f}")
    print(f"         (input/3 - recon) inside GT: {diff_m[gt_b].mean():+.4f}   outside: {diff_m[out].mean():+.4f}")

plt.tight_layout()
plt.savefig(OUT, dpi=110, bbox_inches="tight")
print("\nsaved", OUT)
