#!/usr/bin/env python3
"""
StRegA Training Script with HDF5 data loading, W&B tracking, and checkpoint resume support.
"""

import os
import sys
import time
import argparse
import glob

import numpy as np
import torch
import torch.nn as nn
import torch.distributions as dist
from torch.autograd import Variable
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.cuda.amp import autocast, GradScaler
import torchio as tio
import h5py

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ccevae import VAE
from helpers import rec_loss_fn, geco_beta_update, get_square_mask


def kl_loss_fn_from_tensors(mu, std, sumdim=(1,2,3)):
    """KL divergence loss using mu/std tensors instead of distribution object."""
    z_post = dist.Normal(mu, std)
    z_prior = dist.Normal(0, 1.0)
    kl_div = dist.kl_divergence(z_post, z_prior)
    kl_div = torch.mean(kl_div, dim=sumdim)
    return torch.mean(kl_div)


class DataParallelVAE(nn.Module):
    """
    Wrapper for VAE that returns tensors instead of distribution objects.
    This is required for DataParallel compatibility since distributions 
    can't be gathered across GPUs.
    """
    def __init__(self, vae):
        super().__init__()
        self.vae = vae
        
    def forward(self, x, sample=True, **kwargs):
        # Use the encode method to get mu and std tensors
        mu, std = self.vae.encode(x, **kwargs)
        
        # Sample from the latent distribution
        if sample:
            z_dist = dist.Normal(mu, std)
            z_sample = z_dist.rsample()
        else:
            z_sample = mu
        
        # Decode to get reconstruction
        x_rec = self.vae.decode(z_sample)
        
        # Return tensors that can be gathered by DataParallel
        return x_rec, mu, std
    
    def state_dict(self, *args, **kwargs):
        return self.vae.state_dict(*args, **kwargs)
    
    def load_state_dict(self, *args, **kwargs):
        return self.vae.load_state_dict(*args, **kwargs)


class HDF5TorchIODataset(tio.SubjectsDataset):
    """
    TorchIO-compatible dataset that reads from HDF5 files.
    This is compatible with TorchIO Queue and provides the dry_iter() method.
    """
    def __init__(self, h5_path, indices=None, transform=None):
        self.h5_path = h5_path
        self.transform = transform
        
        # Open file to get keys
        with h5py.File(h5_path, 'r', swmr=True) as f:
            all_keys = list(f.keys())
        
        if indices is not None:
            self.keys = [all_keys[i] for i in indices if i < len(all_keys)]
        else:
            self.keys = all_keys
        
        # Create subjects list for TorchIO compatibility
        self._subjects = []
        for key in self.keys:
            subject = tio.Subject(
                image=tio.ScalarImage(tensor=torch.zeros(1, 1, 1, 1)),  # Placeholder
                key=key,
            )
            self._subjects.append(subject)
    
    def __len__(self):
        return len(self.keys)
    
    def __getitem__(self, index):
        key = self.keys[index]
        
        with h5py.File(self.h5_path, 'r', swmr=True) as f:
            # Data is directly under each key as a dataset (not nested in 'data' group)
            data = f[key][:]
        
        # Convert to tensor [C, D, H, W]
        if data.ndim == 3:
            data = data[np.newaxis, ...]  # Add channel dim
        
        tensor = torch.from_numpy(data).float()
        
        # Create TorchIO subject
        subject = tio.Subject(
            image=tio.ScalarImage(tensor=tensor),
            key=key,
        )
        
        if self.transform:
            subject = self.transform(subject)
        
        return subject
    
    def dry_iter(self):
        """Required by TorchIO Queue for parallel loading."""
        return iter(self._subjects)


def torchio_collate_fn(batch):
    """
    Custom collate function for TorchIO Queue output.
    TorchIO Queue returns list of Subject dicts with structure:
    {'image': {'data': tensor, ...}, 'location': tensor, ...}
    """
    images = []
    for item in batch:
        if isinstance(item, dict) and 'image' in item:
            img_data = item['image']['data']
            # Squeeze the last dimension (patch depth = 1 for 2D)
            if img_data.shape[-1] == 1:
                img_data = img_data.squeeze(-1)
            images.append(img_data)
        elif isinstance(item, tio.Subject):
            img_data = item['image']['data']
            if img_data.shape[-1] == 1:
                img_data = img_data.squeeze(-1)
            images.append(img_data)
    
    if images:
        return torch.stack(images, dim=0)
    return torch.tensor([])


def init_tracker(args, method_name, run_type, config_overrides=None):
    """Initialize experiment tracker (W&B wrapper)."""
    class DummyTracker:
        def log_epoch_metrics(self, *args, **kwargs): pass
        def save_artifact(self, *args, **kwargs): pass
        def finish(self, *args, **kwargs): pass
    
    if args.wandb_mode == 'disabled':
        return DummyTracker()
    
    try:
        import wandb
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.train_id,
            group=args.wandb_group,
            tags=args.wandb_tags,
            mode=args.wandb_mode,
            config=vars(args),
        )
        
        class WandbTracker:
            def log_epoch_metrics(self, epoch, metrics, primary_metric=None, lower_is_better=True):
                wandb.log(metrics, step=epoch)
            
            def save_artifact(self, path, artifact_type, description):
                artifact = wandb.Artifact(os.path.basename(path), type=artifact_type)
                artifact.add_file(path)
                wandb.log_artifact(artifact)
            
            def finish(self, total_time=None, avg_epoch_time=None, generate_notion=False):
                if total_time:
                    wandb.summary['total_time'] = total_time
                if avg_epoch_time:
                    wandb.summary['avg_epoch_time'] = avg_epoch_time
                wandb.finish()
        
        return WandbTracker()
    except Exception as e:
        print(f"Warning: Failed to initialize W&B: {e}")
        return DummyTracker()


def main():
    parser = argparse.ArgumentParser(description='StRegA Training with HDF5')
    
    # Data arguments
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to HDF5 training data')
    parser.add_argument('--save_path', type=str, required=True,
                        help='Path to save checkpoints')
    parser.add_argument('--train_id', type=str, required=True,
                        help='Training run identifier')
    
    # Training arguments
    parser.add_argument('--num_epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--val_split', type=float, default=0.1,
                        help='Validation split ratio')
    parser.add_argument('--z_dim', type=int, default=1024,
                        help='Latent dimension')
    parser.add_argument('--fmap_sizes', type=int, nargs='+', default=[16, 64, 256, 1024],
                        help='Encoder/decoder feature-map sizes per block')
    parser.add_argument('--ce_factor', type=float, default=0.5,
                        help='Context encoding factor (0-1)')
    parser.add_argument('--beta', type=float, default=0.01,
                        help='KL divergence weight')
    
    # TorchIO Queue arguments
    parser.add_argument('--patch_size', type=int, nargs=3, default=[256, 256, 1],
                        help='Patch size for sampling')
    parser.add_argument('--patches_per_volume', type=int, default=64,
                        help='Number of patches per volume')
    parser.add_argument('--queue_length', type=int, default=1024,
                        help='TorchIO queue length')
    parser.add_argument('--max_iters_per_epoch', type=int, default=2000,
                        help='Max training iterations per epoch')
    
    # Hardware arguments
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU device ID')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    
    # W&B Tracking Arguments
    parser.add_argument('--wandb_project', type=str, default='strega',
                        help='W&B project name')
    parser.add_argument('--wandb_entity', type=str, default=None,
                        help='W&B entity')
    parser.add_argument('--wandb_run_name', type=str, default=None,
                        help='W&B run name')
    parser.add_argument('--wandb_group', type=str, default=None,
                        help='W&B group')
    parser.add_argument('--wandb_tags', type=str, nargs='*', default=[],
                        help='W&B tags')
    parser.add_argument('--wandb_mode', type=str, default='disabled',
                        choices=['online', 'offline', 'disabled'],
                        help='W&B mode')
    
    # Resume training arguments
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--auto_resume', action='store_true',
                        help='Automatically find and resume from latest checkpoint')
    
    args = parser.parse_args()
    
    # Force unbuffered output
    sys.stdout.reconfigure(line_buffering=True)
    
    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Setup device
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}", flush=True)
    
    # Create save directory
    os.makedirs(args.save_path, exist_ok=True)
    
    # Initialize tracker
    tracker = init_tracker(
        args=args,
        method_name='strega',
        run_type='train',
        config_overrides=None
    )
    
    # Count samples in HDF5
    with h5py.File(args.data_path, 'r', swmr=True) as f:
        total_samples = len(f.keys())
    print(f"Total samples in dataset: {total_samples}", flush=True)
    
    # Split indices
    indices = list(range(total_samples))
    np.random.shuffle(indices)
    val_size = int(total_samples * args.val_split)
    train_indices = indices[val_size:]
    val_indices = indices[:val_size]
    
    print(f"Train samples: {len(train_indices)}", flush=True)
    print(f"Val samples: {len(val_indices)}", flush=True)
    
    # Create datasets
    trainset = HDF5TorchIODataset(args.data_path, indices=train_indices)
    valset = HDF5TorchIODataset(args.data_path, indices=val_indices)
    
    # Create TorchIO queues
    print("Creating TorchIO queues...", flush=True)
    patch_size = tuple(args.patch_size)
    
    print(f"  Creating train queue...", flush=True)
    train_queue = tio.data.Queue(
        subjects_dataset=trainset,
        max_length=args.queue_length,
        samples_per_volume=args.patches_per_volume,
        sampler=tio.data.UniformSampler(patch_size=patch_size),
        num_workers=args.num_workers,
    )
    print("  Train queue created", flush=True)
    
    print(f"  Creating val queue...", flush=True)
    val_queue = tio.data.Queue(
        subjects_dataset=valset,
        max_length=args.queue_length // 2,
        samples_per_volume=args.patches_per_volume // 2,
        sampler=tio.data.UniformSampler(patch_size=patch_size),
        num_workers=args.num_workers,
    )
    print("  Val queue created", flush=True)
    
    # Create dataloaders
    train_loader = DataLoader(
        dataset=train_queue,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=torchio_collate_fn
    )
    
    val_loader = DataLoader(
        dataset=val_queue,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=torchio_collate_fn
    )
    
    # Create model
    print("Creating model...", flush=True)
    input_size = (1, 256, 256)
    model_feature_map_sizes = tuple(args.fmap_sizes)
    print(f"  fmap_sizes={model_feature_map_sizes}  z_dim={args.z_dim}", flush=True)
    
    model = VAE(
        input_size=input_size,
        z_dim=args.z_dim,
        fmap_sizes=model_feature_map_sizes,
        conv_op=nn.Conv2d,
        tconv_op=nn.ConvTranspose2d,
        activation_op=torch.nn.PReLU
    )
    model.d = 2
    model.to(device)
    
    # Wrap with DataParallelVAE for tensor-only output (needed for DataParallel gather)
    dp_model = DataParallelVAE(model)
    dp_model.to(device)
    
    # Use DataParallel if multiple GPUs
    n_gpus = torch.cuda.device_count()
    if n_gpus > 1:
        print(f"Using DataParallel with {n_gpus} GPUs")
        dp_model = nn.DataParallel(dp_model)
    dp_model.d = 2
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create optimizer and scaler
    optimizer = Adam(model.parameters(), lr=args.lr)
    scaler = GradScaler()
    
    # Resume from checkpoint
    start_epoch = 0
    best_val_loss = float('inf')
    
    resume_path = args.resume
    if args.auto_resume and resume_path is None:
        pattern = os.path.join(args.save_path, f'{args.train_id}-epoch-*.pth.tar')
        checkpoints = glob.glob(pattern)
        if checkpoints:
            def get_epoch(path):
                try:
                    return int(path.split('-epoch-')[-1].replace('.pth.tar', ''))
                except:
                    return -1
            checkpoints.sort(key=get_epoch, reverse=True)
            resume_path = checkpoints[0]
            print(f"Auto-resume: Found checkpoint {resume_path}")
    
    if resume_path and os.path.exists(resume_path):
        print(f"Resuming from checkpoint: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device)
        
        # Handle DataParallel state dict
        state_dict = checkpoint['state_dict']
        if n_gpus > 1 and not list(state_dict.keys())[0].startswith('module.'):
            state_dict = {f'module.{k}': v for k, v in state_dict.items()}
        elif n_gpus <= 1 and list(state_dict.keys())[0].startswith('module.'):
            state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        
        model.load_state_dict(state_dict)
        optimizer.load_state_dict(checkpoint['optimizer'])
        if 'AMPScaler' in checkpoint:
            scaler.load_state_dict(checkpoint['AMPScaler'])
        if 'epoch' in checkpoint:
            start_epoch = checkpoint['epoch'] + 1
        if 'val_loss' in checkpoint:
            best_val_loss = checkpoint['val_loss']
        print(f"  Resumed from epoch {start_epoch-1}, best_val_loss={best_val_loss:.4f}")
    
    # Training settings
    ce_factor = args.ce_factor
    beta = args.beta
    theta = 1.0
    
    print("Starting training...")
    print(f"  Epochs: {args.num_epochs} (starting from {start_epoch})")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.lr}")
    print(f"  CE factor: {ce_factor}")
    print(f"  Beta: {beta}")
    print("-" * 50)
    
    training_start_time = time.time()
    epoch_times = []
    
    for epoch in range(start_epoch, args.num_epochs):
        epoch_start = time.time()
        
        # Training phase
        dp_model.train()
        train_losses = []
        print(f'Epoch {epoch}: Train')
        
        for i, data in enumerate(train_loader):
            if i >= args.max_iters_per_epoch:
                break
            
            img = data
            if img.numel() == 0:
                continue
            
            # Normalize
            tmp = img.view(img.shape[0], 1, -1)
            min_vals = tmp.min(2, keepdim=True).values
            max_vals = tmp.max(2, keepdim=True).values
            tmp = (tmp - min_vals) / (max_vals + 1e-8)
            x = tmp.view(img.size())
            
            # Remove NaN rows
            shape = x.shape
            tensor_reshaped = x.reshape(shape[0], -1)
            tensor_reshaped = tensor_reshaped[~torch.any(tensor_reshaped.isnan(), dim=1)]
            
            if tensor_reshaped.shape[0] == 0:
                continue
            
            tensor = tensor_reshaped.reshape(tensor_reshaped.shape[0], *shape[1:]).to(device)
            images = Variable(tensor).to(device)
            optimizer.zero_grad()
            
            # VAE Part
            with autocast():
                loss_vae = 0
                if ce_factor < 1:
                    x_r, mu, std = dp_model(images)
                    kl_loss = kl_loss_fn_from_tensors(mu, std, sumdim=(1, 2, 3)) * beta
                    rec_loss_vae = rec_loss_fn(x_r, images, sumdim=(1, 2, 3))
                    loss_vae = kl_loss + rec_loss_vae
            
            # CE Part
            loss_ce = 0
            if ce_factor > 0:
                ce_tensor = get_square_mask(
                    tensor.shape,
                    square_size=(0, np.max(input_size[1:]) // 2),
                    noise_val=(torch.min(tensor).item(), torch.max(tensor).item()),
                    n_squares=(0, 3),
                )
                ce_tensor = torch.from_numpy(ce_tensor).float().to(device)
                inpt_noisy = torch.where(ce_tensor != 0, ce_tensor, tensor)
                
                with autocast():
                    x_rec_ce, _, _ = dp_model(inpt_noisy)
                    rec_loss_ce = rec_loss_fn(x_rec_ce, images, sumdim=(1, 2, 3))
                    loss_ce = rec_loss_ce
                    loss = (1.0 - ce_factor) * loss_vae + ce_factor * loss_ce
            else:
                loss = loss_vae
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_losses.append(loss.item())
            if i % 100 == 0:
                print(f"  Epoch {epoch}, iter {i}, loss: {loss.item():.4f}")
        
        # Validation phase
        dp_model.eval()
        val_losses = []
        print(f'Epoch {epoch}: Val')
        
        with torch.no_grad():
            for i, data in enumerate(val_loader):
                if i >= args.max_iters_per_epoch // 4:
                    break
                
                img = data
                if img.numel() == 0:
                    continue
                
                tmp = img.view(img.shape[0], 1, -1)
                min_vals = tmp.min(2, keepdim=True).values
                max_vals = tmp.max(2, keepdim=True).values
                tmp = (tmp - min_vals) / (max_vals + 1e-8)
                x = tmp.view(img.size())
                
                shape = x.shape
                tensor_reshaped = x.reshape(shape[0], -1)
                tensor_reshaped = tensor_reshaped[~torch.any(tensor_reshaped.isnan(), dim=1)]
                
                if tensor_reshaped.shape[0] == 0:
                    continue
                
                tensor = tensor_reshaped.reshape(tensor_reshaped.shape[0], *shape[1:]).to(device)
                images = Variable(tensor).to(device)
                
                x_r, mu, std = dp_model(images)
                kl_loss = kl_loss_fn_from_tensors(mu, std, sumdim=(1, 2, 3)) * beta
                rec_loss = rec_loss_fn(x_r, images, sumdim=(1, 2, 3))
                val_loss = kl_loss + rec_loss
                val_losses.append(val_loss.item())
        
        # Epoch summary
        epoch_time = time.time() - epoch_start
        epoch_times.append(epoch_time)
        avg_train_loss = np.mean(train_losses) if train_losses else 0
        avg_val_loss = np.mean(val_losses) if val_losses else 0
        
        print(f"Epoch {epoch}: train_loss={avg_train_loss:.4f}, val_loss={avg_val_loss:.4f}, time={epoch_time:.1f}s")
        
        # Log to tracker
        tracker.log_epoch_metrics(epoch, {
            'train_loss': avg_train_loss,
            'val_loss': avg_val_loss,
            'epoch_time': epoch_time,
        }, primary_metric='val_loss', lower_is_better=True)
        
        # Save periodic checkpoint (every 20 epochs to save disk space)
        if epoch % 20 == 0 and epoch > 0:
            ckpt_path = os.path.join(args.save_path, f'{args.train_id}-epoch-{epoch}.pth.tar')
            torch.save({
                'epoch': epoch,
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'AMPScaler': scaler.state_dict(),
                'val_loss': avg_val_loss,
            }, ckpt_path)
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_path = os.path.join(args.save_path, f'{args.train_id}_best.pth.tar')
            torch.save({
                'epoch': epoch,
                'state_dict': model.module.state_dict() if hasattr(model, 'module') else model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'AMPScaler': scaler.state_dict(),
                'val_loss': avg_val_loss,
            }, best_path)
            print(f"  --> New best model saved (val_loss={avg_val_loss:.4f})")
    
    # Save final model
    total_time = time.time() - training_start_time
    avg_epoch_time = np.mean(epoch_times) if epoch_times else 0
    
    final_path = os.path.join(args.save_path, f'{args.train_id}_final.pth.tar')
    torch.save({
        'epoch': args.num_epochs - 1,
        'state_dict': model.module.state_dict() if hasattr(model, 'module') else model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'AMPScaler': scaler.state_dict(),
        'val_loss': avg_val_loss,
    }, final_path)
    print(f"Final model saved to: {final_path}")
    
    # Finish tracking
    tracker.finish(total_time=total_time, avg_epoch_time=avg_epoch_time)
    
    print(f"\nTraining complete!")
    print(f"  Total time: {total_time/3600:.2f}h")
    print(f"  Avg epoch time: {avg_epoch_time:.1f}s")
    print(f"  Best val loss: {best_val_loss:.4f}")


if __name__ == '__main__':
    main()
