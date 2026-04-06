#!/usr/bin/env python
"""
StRegA Evaluation Script for BraTS Dataset

This script evaluates StRegA predictions against BraTS ground truth segmentations.
It handles the mapping between HDF5 indices (00000, 00001, ...) and BraTS subject IDs.

Usage:
    python scripts/run_evaluation.py \
        --predictions /path/to/predictions/ \
        --brats_dir /path/to/BraTS_raw/ \
        --output results.csv
"""

import argparse
import os
import sys
import numpy as np
import nibabel as nib
import pandas as pd
from glob import glob
from scipy import ndimage

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def dice_coefficient(true_mask, pred_mask, non_seg_score=1.0):
    """Compute Dice coefficient between two binary masks."""
    true_mask = np.asarray(true_mask).astype(bool)
    pred_mask = np.asarray(pred_mask).astype(bool)
    
    im_sum = true_mask.sum() + pred_mask.sum()
    if im_sum == 0:
        return non_seg_score
    
    intersection = np.logical_and(true_mask, pred_mask)
    return 2. * intersection.sum() / im_sum


def precision_score(true_mask, pred_mask):
    """Compute precision: TP / (TP + FP)"""
    true_mask = np.asarray(true_mask).astype(bool)
    pred_mask = np.asarray(pred_mask).astype(bool)
    
    true_positives = np.sum(np.logical_and(true_mask, pred_mask))
    predicted_positives = np.sum(pred_mask)
    
    if predicted_positives == 0:
        return 1.0 if np.sum(true_mask) == 0 else 0.0
    
    return true_positives / predicted_positives


def recall_score(true_mask, pred_mask):
    """Compute recall (sensitivity): TP / (TP + FN)"""
    true_mask = np.asarray(true_mask).astype(bool)
    pred_mask = np.asarray(pred_mask).astype(bool)
    
    true_positives = np.sum(np.logical_and(true_mask, pred_mask))
    actual_positives = np.sum(true_mask)
    
    if actual_positives == 0:
        return 1.0 if np.sum(pred_mask) == 0 else 0.0
    
    return true_positives / actual_positives


def f1_score(true_mask, pred_mask):
    """Compute F1 score: 2 * (precision * recall) / (precision + recall)"""
    prec = precision_score(true_mask, pred_mask)
    rec = recall_score(true_mask, pred_mask)
    
    if prec + rec == 0:
        return 0.0
    
    return 2 * (prec * rec) / (prec + rec)


def specificity_score(true_mask, pred_mask):
    """Compute specificity: TN / (TN + FP)"""
    true_mask = np.asarray(true_mask).astype(bool)
    pred_mask = np.asarray(pred_mask).astype(bool)
    
    true_negatives = np.sum(np.logical_and(~true_mask, ~pred_mask))
    actual_negatives = np.sum(~true_mask)
    
    if actual_negatives == 0:
        return 1.0
    
    return true_negatives / actual_negatives


def compute_all_metrics(true_mask, pred_mask):
    """Compute all evaluation metrics."""
    return {
        'dice': dice_coefficient(true_mask, pred_mask),
        'precision': precision_score(true_mask, pred_mask),
        'recall': recall_score(true_mask, pred_mask),
        'f1': f1_score(true_mask, pred_mask),
        'specificity': specificity_score(true_mask, pred_mask),
        'gt_volume': int(np.sum(true_mask.astype(bool))),
        'pred_volume': int(np.sum(pred_mask.astype(bool)))
    }


def resize_mask_to_match(pred_mask, target_shape):
    """
    Resize prediction mask to match target shape using nearest neighbor interpolation.
    
    This is needed because:
    - Predictions are 256x256 (from training pipeline)
    - BraTS ground truth is 240x240x155
    """
    if pred_mask.shape == target_shape:
        return pred_mask
    
    # Calculate zoom factors
    zoom_factors = [t / p for t, p in zip(target_shape, pred_mask.shape)]
    
    # Use nearest neighbor interpolation for binary masks
    resized = ndimage.zoom(pred_mask, zoom_factors, order=0)
    
    return resized


def get_brats_subject_mapping(brats_dir):
    """
    Get mapping of BraTS subject folders.
    
    Returns:
        List of (index, subject_id, seg_path) tuples sorted by subject_id
    """
    subject_dirs = sorted(glob(os.path.join(brats_dir, 'BraTS20_Training_*')))
    
    mapping = []
    for idx, subject_dir in enumerate(subject_dirs):
        subject_id = os.path.basename(subject_dir)
        seg_path = os.path.join(subject_dir, f'{subject_id}_seg.nii.gz')
        
        if os.path.exists(seg_path):
            mapping.append((idx, subject_id, seg_path))
        else:
            print(f"Warning: No segmentation found for {subject_id}")
    
    return mapping


def main():
    parser = argparse.ArgumentParser(
        description='StRegA Evaluation Script for BraTS Dataset'
    )
    parser.add_argument(
        '--predictions', '-p',
        type=str,
        required=True,
        help='Directory containing prediction masks'
    )
    parser.add_argument(
        '--brats_dir', '-b',
        type=str,
        required=True,
        help='Directory containing BraTS_raw folders'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        default='evaluation_results.csv',
        help='Output CSV file path'
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Print per-subject results'
    )
    
    args = parser.parse_args()
    
    # Get BraTS subject mapping
    print("Loading BraTS subject mapping...")
    brats_mapping = get_brats_subject_mapping(args.brats_dir)
    print(f"Found {len(brats_mapping)} BraTS subjects with segmentations")
    
    # Get prediction files
    pred_files = sorted(glob(os.path.join(args.predictions, '*_anomaly_mask.nii.gz')))
    print(f"Found {len(pred_files)} prediction files")
    
    if len(pred_files) == 0:
        print("Error: No prediction files found!")
        return
    
    # Evaluate each prediction
    results = []
    matched = 0
    shape_mismatches = 0
    
    for pred_path in pred_files:
        # Extract index from prediction filename (e.g., "00000_anomaly_mask.nii.gz" -> 0)
        base_name = os.path.basename(pred_path)
        pred_idx_str = base_name.replace('_anomaly_mask.nii.gz', '')
        
        try:
            pred_idx = int(pred_idx_str)
        except ValueError:
            print(f"Warning: Could not parse index from {base_name}")
            continue
        
        # Find matching BraTS subject
        if pred_idx >= len(brats_mapping):
            print(f"Warning: No BraTS subject for index {pred_idx}")
            continue
        
        idx, subject_id, gt_path = brats_mapping[pred_idx]
        
        if args.verbose:
            print(f"\nEvaluating: {pred_idx_str} -> {subject_id}")
        
        # Load prediction mask
        pred_nii = nib.load(pred_path)
        pred_mask = pred_nii.get_fdata()
        pred_mask = (pred_mask > 0).astype(np.float32)
        
        # Load ground truth mask (BraTS has multi-class labels, binarize)
        gt_nii = nib.load(gt_path)
        gt_mask = gt_nii.get_fdata()
        gt_mask = (gt_mask > 0).astype(np.float32)  # Any tumor class -> 1
        
        # Handle shape mismatch
        if pred_mask.shape != gt_mask.shape:
            if args.verbose:
                print(f"  Resizing prediction from {pred_mask.shape} to {gt_mask.shape}")
            pred_mask = resize_mask_to_match(pred_mask, gt_mask.shape)
            shape_mismatches += 1
        
        # Compute metrics
        metrics = compute_all_metrics(gt_mask, pred_mask)
        metrics['pred_idx'] = pred_idx_str
        metrics['subject_id'] = subject_id
        results.append(metrics)
        matched += 1
        
        if args.verbose:
            print(f"  Dice: {metrics['dice']:.4f}")
            print(f"  Precision: {metrics['precision']:.4f}")
            print(f"  Recall: {metrics['recall']:.4f}")
            print(f"  F1: {metrics['f1']:.4f}")
    
    if len(results) == 0:
        print("Error: No subjects could be evaluated!")
        return
    
    # Create results DataFrame
    df = pd.DataFrame(results)
    
    # Reorder columns
    cols = ['pred_idx', 'subject_id', 'dice', 'precision', 'recall', 'f1', 
            'specificity', 'gt_volume', 'pred_volume']
    df = df[cols]
    
    # Save results
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"\nResults saved to: {args.output}")
    
    # Print summary statistics
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    print(f"Subjects evaluated: {len(df)}")
    print(f"Shape mismatches (resized): {shape_mismatches}")
    print("-"*60)
    
    for metric in ['dice', 'precision', 'recall', 'f1', 'specificity']:
        mean_val = df[metric].mean()
        std_val = df[metric].std()
        min_val = df[metric].min()
        max_val = df[metric].max()
        median_val = df[metric].median()
        print(f"{metric.upper():12s}: {mean_val:.4f} ± {std_val:.4f} "
              f"(median: {median_val:.4f}, min: {min_val:.4f}, max: {max_val:.4f})")
    
    print("-"*60)
    print(f"Avg GT volume:   {df['gt_volume'].mean():.0f} voxels")
    print(f"Avg Pred volume: {df['pred_volume'].mean():.0f} voxels")
    print("="*60)


if __name__ == '__main__':
    main()
