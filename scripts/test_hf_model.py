#!/usr/bin/env python
"""Test HuggingFace pretrained model on BraTS FAST and compare with our model."""

import argparse
import h5py
import numpy as np
import os
import sys
import torch
from torch.cuda.amp import autocast
from skimage import morphology, filters
from torchio import transforms
from scipy.ndimage import zoom

def run_inference(model, vol, device):
    """Run StRegA inference pipeline."""
    # Preprocess
    vol = np.moveaxis(vol, 2, 0)  # (D,H,W)
    data_item = torch.tensor(vol).unsqueeze(0).float()
    target_shape = (vol.shape[0], 256, 256)
    out = transforms.CropOrPad(target_shape)(data_item)
    out = out.squeeze(0).unsqueeze(1)  # (D, 1, 256, 256)

    # Normalize per-slice
    volume = out.to(device)
    volume_flat = volume.view(volume.shape[0], 1, -1)
    min_vals = volume_flat.min(dim=2, keepdim=True).values
    max_vals = volume_flat.max(dim=2, keepdim=True).values
    valid_max = max_vals != 0
    volume_flat_norm = torch.where(valid_max, (volume_flat - min_vals) / torch.where(valid_max, max_vals, torch.ones_like(max_vals)), volume_flat)
    volume_norm = volume_flat_norm.view(volume.shape)
    volume_norm = torch.nan_to_num(volume_norm, nan=0.0)

    # Inference
    with torch.no_grad():
        with autocast():
            reconstruction, _ = model(volume_norm)
    reconstruction = reconstruction.float()

    # Post-processing
    diff_map = (reconstruction.cpu().numpy() - volume_norm.cpu().numpy())
    m_diff_mask = diff_map.copy()
    m_diff_mask[m_diff_mask < 0] = 0
    m_diff_mask[m_diff_mask > 0.2] = 1

    if m_diff_mask.max() > 0:
        val = filters.threshold_otsu(m_diff_mask)
        thr = m_diff_mask > val
    else:
        thr = m_diff_mask > 0
    thr = thr.astype(float)

    final = np.zeros_like(thr)
    for i in range(thr.shape[0]):
        final[i, 0] = morphology.area_opening(thr[i, 0].astype(bool), area_threshold=256).astype(float)

    brain_mask = volume_norm.cpu().numpy() > 0
    final[~brain_mask] = 0
    
    # Convert back to original orientation
    final_3d = final.squeeze(1)
    final_3d = np.moveaxis(final_3d, 0, 2)
    
    return final_3d

def compute_dice(pred, gt):
    if pred.shape != gt.shape:
        scale = [gt.shape[i]/pred.shape[i] for i in range(3)]
        pred = zoom(pred, scale, order=1)
    pred_bin = (pred > 0).astype(float)
    intersection = np.sum(pred_bin * gt)
    dice = (2 * intersection) / (np.sum(pred_bin) + np.sum(gt) + 1e-8)
    return dice, np.sum(pred_bin), np.sum(gt), intersection

def main():
    parser = argparse.ArgumentParser(description='Compare HuggingFace pretrained model with our model on BraTS')
    parser.add_argument('--data', type=str, required=True, help='Path to BraTS T2 FAST HDF5 file')
    parser.add_argument('--gt', type=str, required=True, help='Path to binary tumor GT HDF5 file')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to our best checkpoint')
    parser.add_argument('--n_subjects', type=int, default=10, help='Number of subjects to test')
    args = parser.parse_args()

    device = torch.device('cuda:0')

    print("Loading HuggingFace model...")
    from transformers import AutoModel
    modelHF = AutoModel.from_pretrained('soumickmj/StRegA_cceVAE2D_Brain_MOOD_IXIT1_IXIT2_IXIPD', trust_remote_code=True)
    model_hf = modelHF.model.to(device)
    model_hf.eval()

    print("Loading our best model...")
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from ccevae import VAE
    import torch.nn as nn
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model_ours = VAE(
        input_size=(1, 256, 256),
        z_dim=1024,
        fmap_sizes=(16, 64, 256, 1024),
        conv_op=nn.Conv2d,
        tconv_op=nn.ConvTranspose2d,
        activation_op=torch.nn.PReLU
    )
    model_ours.d = 2
    model_ours.load_state_dict(checkpoint['state_dict'])
    model_ours.to(device)
    model_ours.eval()

    t2_fast = h5py.File(args.data, 'r')
    tumor_gt = h5py.File(args.gt, 'r')

    print(f"\n=== Comparing HuggingFace vs Our Model ({args.n_subjects} subjects) ===")
    print(f"{'Subject':<10} {'HF Dice':>10} {'Our Dice':>10} {'HF Pred':>12} {'Our Pred':>12} {'GT':>10}")
    print("-" * 70)

    hf_dices, our_dices = [], []
    for i in range(args.n_subjects):
        subj = f'{i:05d}'
        vol = t2_fast[subj][:]
        gt = tumor_gt[subj][:].astype(float)

        pred_hf = run_inference(model_hf, vol, device)
        dice_hf, pred_hf_sum, gt_sum, _ = compute_dice(pred_hf, gt)

        pred_ours = run_inference(model_ours, vol, device)
        dice_ours, pred_ours_sum, _, _ = compute_dice(pred_ours, gt)

        print(f"{subj:<10} {dice_hf:>10.4f} {dice_ours:>10.4f} {pred_hf_sum:>12.0f} {pred_ours_sum:>12.0f} {gt_sum:>10.0f}")
        hf_dices.append(dice_hf)
        our_dices.append(dice_ours)

    print("-" * 70)
    print(f"{'Average':<10} {np.mean(hf_dices):>10.4f} {np.mean(our_dices):>10.4f}")

    t2_fast.close()
    tumor_gt.close()


if __name__ == '__main__':
    main()
