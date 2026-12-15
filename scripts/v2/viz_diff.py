"""Save side-by-side PNG of input/recon/diff/mask/GT for one synth pair."""
import sys, os, numpy as np, nibabel as nib, h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

cfg_dir   = sys.argv[1]      # e.g. results_v2/cfg7_mood_ixi_3t_t1t2_synth
idx       = sys.argv[2]      # "00015"
out_png   = sys.argv[3]

# Load pair id
pid_path = os.path.join(cfg_dir,'pair_ids.txt')
if not os.path.exists(pid_path):
    pid_path = 'results_v2/synth_test/pair_ids.txt'
pairs = dict(l.strip().split('\t') for l in open(pid_path))
pair = pairs[idx]
print('pair:', pair)

# Inputs
h5 = h5py.File('results_v2/synth_test/synth_t1_fast.h5','r')
keys = sorted(h5.keys())
in_vol = np.array(h5[idx])  # (D,H,W) categorical {0,1,2,3}
h5.close()
gt = nib.load(f'results_v2/synth_test/raw/{pair}_gt.nii.gz').get_fdata()

recon = nib.load(os.path.join(cfg_dir, f'{idx}_reconstruction.nii.gz')).get_fdata()
diff  = nib.load(os.path.join(cfg_dir, f'{idx}_diff_map.nii.gz')).get_fdata()
mask  = nib.load(os.path.join(cfg_dir, f'{idx}_anomaly_mask.nii.gz')).get_fdata()

print('in_vol shape', in_vol.shape, 'unique', np.unique(in_vol))
print('recon shape', recon.shape, 'range', recon.min(), recon.max())
print('diff shape', diff.shape, 'range', diff.min(), diff.max(), 'mean', diff.mean())
print('mask shape', mask.shape, 'unique', np.unique(mask))
print('gt shape', gt.shape, 'unique', np.unique(gt), 'voxels', int(gt.sum()))

# Pick slice with max GT
gt_per_slice = gt.sum(axis=(1,2)) if gt.shape[0]==in_vol.shape[0] else gt.sum(axis=(0,1))
ax = 0
if gt.shape[0] != in_vol.shape[0]:
    # gt may be (H,W,D)
    if gt.shape[-1] == in_vol.shape[0]:
        gt = np.transpose(gt, (2,0,1))
    elif gt.shape[0] == in_vol.shape[0]:
        pass
gt_per_slice = gt.sum(axis=(1,2))
s = int(np.argmax(gt_per_slice))
print('best slice', s, 'gt voxels in slice', int(gt_per_slice[s]))

fig, axes = plt.subplots(1, 5, figsize=(20,4))
imgs = [
    (in_vol[s],         'input (FAST seg)', 'gray', None),
    (recon[s],          'reconstruction',   'gray', None),
    (diff[s],           f'diff (max={diff[s].max():.3f})', 'hot', None),
    (mask[s],           'anomaly_mask',     'Reds',  (0,1)),
    (gt[s],             'GT',               'Greens',(0,1)),
]
for i,(img,title,cm,vr) in enumerate(imgs):
    if vr is None:
        axes[i].imshow(img, cmap=cm)
    else:
        axes[i].imshow(img, cmap=cm, vmin=vr[0], vmax=vr[1])
    axes[i].set_title(title)
    axes[i].axis('off')
plt.suptitle(f'{pair}  slice={s}')
plt.tight_layout()
plt.savefig(out_png, dpi=110, bbox_inches='tight')
print('saved', out_png)

# Stats: how does diff distribute inside vs outside GT?
gt_b = gt > 0.5
brain = in_vol > 0
out_brain = brain & ~gt_b
print(f'\ndiff stats:')
print(f'  inside GT     : mean={diff[gt_b].mean():.4f}  max={diff[gt_b].max():.4f}  n={gt_b.sum()}')
print(f'  brain ex GT   : mean={diff[out_brain].mean():.4f}  max={diff[out_brain].max():.4f}  n={out_brain.sum()}')
print(f'  ratio in/out  : {diff[gt_b].mean() / max(diff[out_brain].mean(),1e-9):.3f}')

# Reconstruction identity check
err = np.abs(recon - in_vol/3.0)  # input scaled to [0,1] like model sees
print(f'\nrecon vs input(scaled /3):  mean|err|={err.mean():.4f}  max={err.max():.4f}')
print(f'  -> if << 0.1, model is near-identity')
