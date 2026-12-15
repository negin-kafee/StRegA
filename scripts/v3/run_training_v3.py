#!/usr/bin/env python3
"""StRegA training v3 — paper-faithful preprocessing + augmentation.

Differences from scripts/run_training.py:
  1) Dataset-wide zero-mean unit-variance normalization (paper Sec 3.2.1) instead
     of per-volume (x-min)/max. Stats are loaded from --norm_stats JSON produced
     by scripts/v3/compute_norm_stats.py.
  2) Full tio data augmentation pipeline applied to the 3D volume before patch
     extraction, matching paper specs:
       - RandomBiasField (coefficients=0.5, order=3)
       - RandomNoise (std ∈ U[0, 0.25])
       - RandomGamma (log_gamma ∈ U[-0.3, +0.3])
       - RandomGhosting (num_ghosts ∈ U[4, 10])
       - RandomFlip (LR + AP)
       - RandomAffine (degrees ∈ U[-35, +35], NN interp)
       - additional small RandomAffine for ±15° rotation
  3) Default num_epochs=70 (paper).

Everything else (architecture, ce_factor, beta, KL trick, optimiser, AMP) matches
scripts/run_training.py exactly.
"""

import argparse
import glob
import json
import os
import sys
import time

import h5py
import numpy as np
import torch
import torch.distributions as dist
import torch.nn as nn
import torchio as tio
from torch.autograd import Variable
from torch.cuda.amp import GradScaler, autocast
from torch.optim import Adam
from torch.utils.data import DataLoader

# Add repo root to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from ccevae import VAE
from helpers import get_square_mask, rec_loss_fn


def kl_loss_fn_from_tensors(mu, std, sumdim=(1, 2, 3)):
    z_post = dist.Normal(mu, std)
    z_prior = dist.Normal(0, 1.0)
    kl_div = dist.kl_divergence(z_post, z_prior)
    kl_div = torch.mean(kl_div, dim=sumdim)
    return torch.mean(kl_div)


class DataParallelVAE(nn.Module):
    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def forward(self, x, sample=True, **kwargs):
        mu, std = self.vae.encode(x, **kwargs)
        if sample:
            z_dist = dist.Normal(mu, std)
            z_sample = z_dist.rsample()
        else:
            z_sample = mu
        x_rec = self.vae.decode(z_sample)
        return x_rec, mu, std

    def state_dict(self, *args, **kwargs):
        return self.vae.state_dict(*args, **kwargs)

    def load_state_dict(self, *args, **kwargs):
        return self.vae.load_state_dict(*args, **kwargs)


class HDF5TorchIODataset(tio.SubjectsDataset):
    def __init__(self, h5_path, indices=None, transform=None):
        self.h5_path = h5_path
        self.transform_v3 = transform
        with h5py.File(h5_path, 'r', swmr=True) as f:
            all_keys = list(f.keys())
        self.keys = [all_keys[i] for i in indices] if indices is not None else all_keys
        self._subjects = []
        for key in self.keys:
            self._subjects.append(tio.Subject(
                image=tio.ScalarImage(tensor=torch.zeros(1, 1, 1, 1)),
                key=key,
            ))

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        key = self.keys[index]
        with h5py.File(self.h5_path, 'r', swmr=True) as f:
            data = f[key][:]
        if data.ndim == 3:
            data = data[np.newaxis, ...]
        tensor = torch.from_numpy(data).float()
        subject = tio.Subject(image=tio.ScalarImage(tensor=tensor), key=key)
        if self.transform_v3 is not None:
            subject = self.transform_v3(subject)
        return subject

    def dry_iter(self):
        return iter(self._subjects)


def torchio_collate_fn(batch):
    images = []
    for item in batch:
        if isinstance(item, dict) and 'image' in item:
            img_data = item['image']['data']
        elif isinstance(item, tio.Subject):
            img_data = item['image']['data']
        else:
            continue
        if img_data.shape[-1] == 1:
            img_data = img_data.squeeze(-1)
        images.append(img_data)
    return torch.stack(images, dim=0) if images else torch.tensor([])


def build_train_transform(enable_aug: bool):
    """Paper Sec 3.2.1 augmentation pipeline."""
    if not enable_aug:
        return None
    intensity = tio.Compose([
        tio.RandomBiasField(coefficients=0.5, order=3, p=0.5),
        tio.RandomNoise(mean=0.0, std=(0.0, 0.25), p=0.5),
        tio.RandomGamma(log_gamma=(-0.3, 0.3), p=0.5),
        tio.RandomGhosting(num_ghosts=(4, 10), axes=(0, 1, 2), intensity=(0.5, 1.0), p=0.3),
    ])
    spatial = tio.Compose([
        tio.RandomFlip(axes=(0, 1), flip_probability=0.5),
        tio.RandomAffine(scales=0, degrees=35, image_interpolation='nearest', p=0.5),
        tio.RandomAffine(scales=0, degrees=15, image_interpolation='nearest', p=0.5),
    ])
    return tio.Compose([intensity, spatial])


def init_tracker(args):
    class DummyTracker:
        def log_epoch_metrics(self, *a, **k): pass
        def save_artifact(self, *a, **k): pass
        def finish(self, *a, **k): pass

    if args.wandb_mode == 'disabled':
        return DummyTracker()
    try:
        import wandb
        wandb.init(
            project=args.wandb_project, entity=args.wandb_entity, name=args.train_id,
            group=args.wandb_group, tags=args.wandb_tags, mode=args.wandb_mode,
            config=vars(args),
        )

        class WandbTracker:
            def log_epoch_metrics(self, epoch, metrics, **_):
                wandb.log(metrics, step=epoch)
            def save_artifact(self, *_, **__): pass
            def finish(self, total_time=None, avg_epoch_time=None, **_):
                if total_time: wandb.summary['total_time'] = total_time
                if avg_epoch_time: wandb.summary['avg_epoch_time'] = avg_epoch_time
                wandb.finish()
        return WandbTracker()
    except Exception as e:
        print(f'wandb init failed: {e}')
        return DummyTracker()


def normalize_zscore(img: torch.Tensor, mean: float, std: float) -> torch.Tensor:
    return (img - mean) / max(std, 1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_path', required=True)
    ap.add_argument('--save_path', required=True)
    ap.add_argument('--train_id', required=True)
    ap.add_argument('--norm_stats', required=True, help='JSON from compute_norm_stats.py')
    ap.add_argument('--no_aug', action='store_true', help='disable paper augmentation pipeline')

    ap.add_argument('--num_epochs', type=int, default=70)
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--val_split', type=float, default=0.1)
    ap.add_argument('--z_dim', type=int, default=256)
    ap.add_argument('--fmap_sizes', type=int, nargs='+', default=[64, 128, 256])
    ap.add_argument('--ce_factor', type=float, default=0.5)
    ap.add_argument('--beta', type=float, default=0.01)

    ap.add_argument('--patch_size', type=int, nargs=3, default=[256, 256, 1])
    ap.add_argument('--patches_per_volume', type=int, default=64)
    ap.add_argument('--queue_length', type=int, default=1024)
    ap.add_argument('--max_iters_per_epoch', type=int, default=2000)

    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=42)

    ap.add_argument('--wandb_project', type=str, default='thesis-uad')
    ap.add_argument('--wandb_entity', type=str, default=None)
    ap.add_argument('--wandb_group', type=str, default=None)
    ap.add_argument('--wandb_tags', type=str, nargs='*', default=[])
    ap.add_argument('--wandb_mode', type=str, default='disabled', choices=['online','offline','disabled'])

    ap.add_argument('--resume', type=str, default=None)
    ap.add_argument('--auto_resume', action='store_true')

    args = ap.parse_args()

    sys.stdout.reconfigure(line_buffering=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f'device: {device}', flush=True)

    os.makedirs(args.save_path, exist_ok=True)

    with open(args.norm_stats) as fp:
        stats = json.load(fp)
    NORM_MEAN, NORM_STD = float(stats['mean']), float(stats['std'])
    print(f'norm: mean={NORM_MEAN:.4f}  std={NORM_STD:.4f}', flush=True)

    tracker = init_tracker(args)

    with h5py.File(args.data_path, 'r', swmr=True) as f:
        total = len(f.keys())
    indices = list(range(total)); np.random.shuffle(indices)
    val_size = int(total * args.val_split)
    train_indices, val_indices = indices[val_size:], indices[:val_size]
    print(f'train={len(train_indices)} val={len(val_indices)}', flush=True)

    aug = build_train_transform(enable_aug=not args.no_aug)
    print(f'augmentation: {"ENABLED (paper)" if aug is not None else "DISABLED"}', flush=True)
    trainset = HDF5TorchIODataset(args.data_path, indices=train_indices, transform=aug)
    valset   = HDF5TorchIODataset(args.data_path, indices=val_indices, transform=None)

    patch_size = tuple(args.patch_size)
    train_queue = tio.data.Queue(
        subjects_dataset=trainset, max_length=args.queue_length,
        samples_per_volume=args.patches_per_volume,
        sampler=tio.data.UniformSampler(patch_size=patch_size),
        num_workers=args.num_workers,
    )
    val_queue = tio.data.Queue(
        subjects_dataset=valset, max_length=args.queue_length // 2,
        samples_per_volume=args.patches_per_volume // 2,
        sampler=tio.data.UniformSampler(patch_size=patch_size),
        num_workers=args.num_workers,
    )

    train_loader = DataLoader(train_queue, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, collate_fn=torchio_collate_fn)
    val_loader   = DataLoader(val_queue,   batch_size=args.batch_size, shuffle=False,
                              num_workers=0, collate_fn=torchio_collate_fn)

    print('building model…', flush=True)
    input_size = (1, 256, 256)
    model = VAE(
        input_size=input_size, z_dim=args.z_dim, fmap_sizes=tuple(args.fmap_sizes),
        conv_op=nn.Conv2d, tconv_op=nn.ConvTranspose2d,
        activation_op=torch.nn.PReLU,
    )
    model.d = 2
    model.to(device)
    dp = DataParallelVAE(model).to(device)
    if torch.cuda.device_count() > 1:
        print(f'DataParallel x{torch.cuda.device_count()}')
        dp = nn.DataParallel(dp)
    dp.d = 2
    print(f'params: {sum(p.numel() for p in model.parameters()):,}', flush=True)

    optimizer = Adam(model.parameters(), lr=args.lr)
    scaler = GradScaler()

    start_epoch = 0
    best_val = float('inf')
    resume_path = args.resume
    if args.auto_resume and resume_path is None:
        cks = glob.glob(os.path.join(args.save_path, f'{args.train_id}-epoch-*.pth.tar'))
        if cks:
            cks.sort(key=lambda p: int(p.split('-epoch-')[-1].replace('.pth.tar','')), reverse=True)
            resume_path = cks[0]
    if resume_path and os.path.exists(resume_path):
        print(f'resuming: {resume_path}')
        ck = torch.load(resume_path, map_location=device)
        sd = ck['state_dict']
        if torch.cuda.device_count() > 1 and not list(sd.keys())[0].startswith('module.'):
            sd = {f'module.{k}': v for k, v in sd.items()}
        elif torch.cuda.device_count() <= 1 and list(sd.keys())[0].startswith('module.'):
            sd = {k.replace('module.',''): v for k, v in sd.items()}
        model.load_state_dict(sd)
        optimizer.load_state_dict(ck['optimizer'])
        if 'AMPScaler' in ck: scaler.load_state_dict(ck['AMPScaler'])
        if 'epoch' in ck: start_epoch = ck['epoch'] + 1
        if 'val_loss' in ck: best_val = ck['val_loss']

    ce_factor = args.ce_factor
    beta = args.beta

    print(f'starting training: epochs={args.num_epochs} bs={args.batch_size} lr={args.lr} ce={ce_factor} beta={beta}', flush=True)
    t0 = time.time(); ep_times = []

    for epoch in range(start_epoch, args.num_epochs):
        ep_start = time.time()
        dp.train()
        tr_losses = []
        for i, data in enumerate(train_loader):
            if i >= args.max_iters_per_epoch: break
            img = data
            if img.numel() == 0: continue
            # Dataset-wide z-score
            x = normalize_zscore(img, NORM_MEAN, NORM_STD)
            sh = x.shape
            xr = x.reshape(sh[0], -1)
            xr = xr[~torch.any(xr.isnan(), dim=1)]
            if xr.shape[0] == 0: continue
            tensor = xr.reshape(xr.shape[0], *sh[1:]).to(device)
            images = Variable(tensor).to(device)
            optimizer.zero_grad()

            with autocast():
                loss_vae = 0
                if ce_factor < 1:
                    x_r, mu, std = dp(images)
                    kl = kl_loss_fn_from_tensors(mu, std, sumdim=(1,2,3)) * beta
                    rec = rec_loss_fn(x_r, images, sumdim=(1,2,3))
                    loss_vae = kl + rec
            if ce_factor > 0:
                ce_t = get_square_mask(
                    tensor.shape,
                    square_size=(0, np.max(input_size[1:]) // 2),
                    noise_val=(torch.min(tensor).item(), torch.max(tensor).item()),
                    n_squares=(0, 3),
                )
                ce_t = torch.from_numpy(ce_t).float().to(device)
                noisy = torch.where(ce_t != 0, ce_t, tensor)
                with autocast():
                    x_rec_ce, _, _ = dp(noisy)
                    loss_ce = rec_loss_fn(x_rec_ce, images, sumdim=(1,2,3))
                    loss = (1.0 - ce_factor) * loss_vae + ce_factor * loss_ce
            else:
                loss = loss_vae

            scaler.scale(loss).backward()
            scaler.step(optimizer); scaler.update()
            tr_losses.append(loss.item())
            if i % 100 == 0:
                print(f'  ep{epoch} it{i} loss={loss.item():.4f}', flush=True)

        # Validation
        dp.eval()
        val_losses = []
        with torch.no_grad():
            for i, data in enumerate(val_loader):
                if i >= args.max_iters_per_epoch // 4: break
                img = data
                if img.numel() == 0: continue
                x = normalize_zscore(img, NORM_MEAN, NORM_STD)
                sh = x.shape
                xr = x.reshape(sh[0], -1)
                xr = xr[~torch.any(xr.isnan(), dim=1)]
                if xr.shape[0] == 0: continue
                tensor = xr.reshape(xr.shape[0], *sh[1:]).to(device)
                images = Variable(tensor).to(device)
                x_r, mu, std = dp(images)
                kl = kl_loss_fn_from_tensors(mu, std, sumdim=(1,2,3)) * beta
                rec = rec_loss_fn(x_r, images, sumdim=(1,2,3))
                val_losses.append((kl + rec).item())

        ep_time = time.time() - ep_start
        ep_times.append(ep_time)
        avg_tr = float(np.mean(tr_losses)) if tr_losses else 0.0
        avg_va = float(np.mean(val_losses)) if val_losses else 0.0
        print(f'EPOCH {epoch}: train={avg_tr:.4f}  val={avg_va:.4f}  t={ep_time:.1f}s', flush=True)
        tracker.log_epoch_metrics(epoch, {'train_loss': avg_tr, 'val_loss': avg_va, 'epoch_time': ep_time})

        if epoch % 20 == 0 and epoch > 0:
            ck_path = os.path.join(args.save_path, f'{args.train_id}-epoch-{epoch}.pth.tar')
            torch.save({'epoch': epoch, 'state_dict': model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'AMPScaler': scaler.state_dict(), 'val_loss': avg_va}, ck_path)
        if avg_va < best_val:
            best_val = avg_va
            best_path = os.path.join(args.save_path, f'{args.train_id}_best.pth.tar')
            torch.save({'epoch': epoch, 'state_dict': model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'AMPScaler': scaler.state_dict(), 'val_loss': avg_va}, best_path)
            print(f'  -> new best (val={avg_va:.4f})', flush=True)

    final_path = os.path.join(args.save_path, f'{args.train_id}_final.pth.tar')
    torch.save({'epoch': args.num_epochs - 1, 'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'AMPScaler': scaler.state_dict(), 'val_loss': best_val}, final_path)
    tracker.finish(total_time=time.time()-t0, avg_epoch_time=float(np.mean(ep_times)) if ep_times else 0.0)
    print(f'done. best_val={best_val:.4f}  total={(time.time()-t0)/3600:.2f}h')


if __name__ == '__main__':
    main()
