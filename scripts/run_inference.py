#!/usr/bin/env python
"""
StRegA Inference Script with W&B Tracking

This script wraps the original inference.py to add:
- W&B experiment tracking
- Notion-ready summary generation
- Consistent logging schema

Usage:
    python scripts/run_inference.py --input /path/to/data.h5 --output /path/to/results/ \
        --checkpoint /path/to/checkpoint.pth.tar --wandb_mode=online
"""

import os
import sys
import argparse
import time
import numpy as np
import torch
import torch.nn as nn
import h5py as h5

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import from original inference and tracking
from inference import (
    load_model_from_checkpoint, 
    load_model_from_huggingface,
    load_h5_subjects,
    preprocess_volume_from_array,
    process_single_volume,
    process_single_volume_wrapped,
    save_results_to_h5,
    save_results,
    get_nifti_files,
    preprocess_volume,
    DEFAULT_ANOMALY_THRESHOLD,
)
from tracking import ExperimentTracker, init_tracker


def main():
    parser = argparse.ArgumentParser(
        description='StRegA Inference with W&B Tracking'
    )
    
    # Inference arguments (same as original inference.py)
    parser.add_argument('--input', '-i', type=str, required=True,
                        help='Path to input: NIfTI file, directory of NIfTI files, or HDF5 file')
    parser.add_argument('--output', '-o', type=str, required=True,
                        help='Output directory for results (or .h5 file path for HDF5 output)')
    parser.add_argument('--input_format', type=str, default='auto',
                        choices=['auto', 'nifti', 'h5'],
                        help='Input format: auto (detect from extension), nifti, or h5')
    parser.add_argument('--h5_region', type=str, default=None,
                        help='Region key for HDF5 file (e.g., "brain" for MOOD format)')
    parser.add_argument('--h5_indices', type=str, default=None,
                        help='Comma-separated indices or range (e.g., "0,1,2" or "0-100")')
    parser.add_argument('--checkpoint', '-c', type=str, default=None,
                        help='Path to model checkpoint (uses HuggingFace if not provided)')
    parser.add_argument('--checkpoint_format', type=str, default='pth.tar',
                        choices=['pth.tar', 'ptrh'],
                        help='Checkpoint format: pth.tar (training checkpoint) or ptrh (saved model)')
    parser.add_argument('--fmap_sizes', type=int, nargs='+', default=[16, 64, 256, 1024],
                        help='Encoder/decoder feature-map sizes per block (must match training)')
    parser.add_argument('--z_dim', type=int, default=1024,
                        help='Latent dimension (must match training)')
    parser.add_argument('--device', '-d', type=str, default='cuda:0',
                        help='Device to run inference on (default: cuda:0)')
    parser.add_argument('--area_threshold', type=int, default=256,
                        help='Minimum area for morphological opening (default: 256)')
    parser.add_argument('--anomaly_threshold', type=float, default=DEFAULT_ANOMALY_THRESHOLD,
                        help=f'Initial threshold for anomaly detection (default: {DEFAULT_ANOMALY_THRESHOLD})')
    
    # === Performance Arguments ===
    parser.add_argument('--batch_size', type=int, default=1,
                        help='Batch size for inference (default: 1)')
    parser.add_argument('--num_workers', type=int, default=0,
                        help='Number of worker processes for data loading (default: 0)')
    
    # === W&B Tracking Arguments ===
    parser.add_argument('--wandb_project', type=str, default='strega',
                        help='W&B project name')
    parser.add_argument('--wandb_entity', type=str, default=None,
                        help='W&B entity (team/username)')
    parser.add_argument('--wandb_run_name', type=str, default=None,
                        help='W&B run name (auto-generated if not provided)')
    parser.add_argument('--wandb_group', type=str, default=None,
                        help='W&B group for organizing related runs')
    parser.add_argument('--wandb_tags', type=str, default=None,
                        help='Comma-separated W&B tags')
    parser.add_argument('--wandb_mode', type=str, default='disabled',
                        choices=['online', 'offline', 'disabled'],
                        help='W&B mode: online, offline, or disabled')
    parser.add_argument('--out_dir', type=str, default=None,
                        help='Output directory for logs, summaries, etc.')
    parser.add_argument('--run_note', type=str, default=None,
                        help='Note/hypothesis for this run')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    
    args = parser.parse_args()
    
    # Force unbuffered output
    sys.stdout.reconfigure(line_buffering=True)
    
    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Setup device
    if 'cuda' in args.device and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = torch.device('cpu')
    else:
        device = torch.device(args.device)
    
    # Multi-GPU setup
    multi_gpu = torch.cuda.device_count() > 1
    print(f"Using device: {device}")
    if multi_gpu:
        print(f"Multi-GPU mode: {torch.cuda.device_count()} GPUs available")
    
    # === Initialize Experiment Tracker ===
    tracker = init_tracker(
        args=args,
        method_name='strega',
        run_type='inference',
        config_overrides={
            'dataset': {
                'dataset/test_source': os.path.basename(args.input),
                'dataset/format': 'HDF5' if args.input.endswith('.h5') else 'NIfTI',
            },
            'inference': {
                'checkpoint': args.checkpoint,
                'checkpoint_format': args.checkpoint_format,
                'area_threshold': args.area_threshold,
                'anomaly_threshold': args.anomaly_threshold,
                'batch_size': args.batch_size,
                'num_workers': args.num_workers,
                'multi_gpu': multi_gpu,
            }
        }
    )
    
    start_time = time.time()
    
    # Load model
    if args.checkpoint:
        print(f"Loading model from checkpoint: {args.checkpoint}")
        model = load_model_from_checkpoint(args.checkpoint, device, args.checkpoint_format,
                                           fmap_sizes=tuple(args.fmap_sizes), z_dim=args.z_dim)
    else:
        model = load_model_from_huggingface(device)
    
    # Multi-GPU setup using DataParallel
    # Wrap model to handle StRegA's tuple output (reconstruction, Normal distribution)
    is_wrapped = False
    if multi_gpu:
        print(f"Enabling DataParallel for {torch.cuda.device_count()} GPUs")
        
        class DataParallelWrapper(nn.Module):
            """Wrapper to make StRegA compatible with DataParallel"""
            def __init__(self, model):
                super().__init__()
                self.model = model
            
            def forward(self, x):
                reconstruction, _ = self.model(x)  # Discard Normal distribution for inference
                return reconstruction
        
        wrapped_model = DataParallelWrapper(model)
        model = nn.DataParallel(wrapped_model)
        is_wrapped = True
        device = torch.device('cuda')
    
    # Detect input format
    input_format = args.input_format
    if input_format == 'auto':
        if args.input.endswith('.h5') or args.input.endswith('.hdf5'):
            input_format = 'h5'
        else:
            input_format = 'nifti'
    
    # Parse HDF5 indices if provided
    h5_indices = None
    if args.h5_indices:
        try:
            if args.h5_indices.count('-') == 1 and not args.h5_indices.startswith('-'):
                parts = args.h5_indices.split('-')
                if len(parts) == 2 and parts[0].strip().isdigit() and parts[1].strip().isdigit():
                    start = int(parts[0].strip())
                    end = int(parts[1].strip())
                    h5_indices = list(range(start, end + 1))
                else:
                    raise ValueError(f"Invalid range format: {args.h5_indices}")
            else:
                h5_indices = [int(x.strip()) for x in args.h5_indices.split(',') if x.strip()]
        except ValueError as e:
            print(f"Error parsing --h5_indices '{args.h5_indices}': {e}")
            return
    
    # Process based on input format
    all_stats = []
    num_processed = 0
    
    if input_format == 'h5':
        print(f"Processing HDF5 file: {args.input}")
        
        # Determine output format
        if args.output.endswith('.h5') or args.output.endswith('.hdf5'):
            os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
            output_h5 = True
        else:
            os.makedirs(args.output, exist_ok=True)
            output_h5 = False
        
        h5_out = None
        try:
            if output_h5:
                h5_out = h5.File(args.output, 'w')
            
            for subject_key, vol_data in load_h5_subjects(args.input, args.h5_region, h5_indices):
                print(f"  Processing subject: {subject_key}")
                
                volume, original_shape = preprocess_volume_from_array(vol_data)
                
                # Use wrapped version for DataParallel models
                anomaly_mask, diff_map, reconstruction, stats = process_single_volume_wrapped(
                    model, volume, device, args.area_threshold, args.anomaly_threshold, 
                    is_wrapped=is_wrapped
                )
                stats['subject'] = subject_key
                all_stats.append(stats)
                num_processed += 1
                
                print(f"    Anomalous voxels: {stats['anomalous_voxels']}")
                print(f"    Anomaly percentage: {stats['anomaly_percentage']:.4f}%")
                
                # Log per-subject metrics
                tracker.log_metrics({
                    'anomaly_percentage': stats['anomaly_percentage'],
                    'anomalous_voxels': stats['anomalous_voxels'],
                }, step=num_processed, prefix='subject')
                
                if output_h5:
                    save_results_to_h5(h5_out, anomaly_mask, diff_map, reconstruction,
                                       original_shape, subject_key)
                else:
                    affine = np.eye(4)
                    save_results(args.output, anomaly_mask, diff_map, reconstruction,
                                original_shape, affine, subject_key)
        finally:
            if h5_out is not None:
                h5_out.close()
    
    else:
        # NIfTI input
        nifti_files = get_nifti_files(args.input)
        
        if len(nifti_files) == 0:
            print(f"Error: No NIfTI files found in {args.input}")
            return
        
        print(f"Found {len(nifti_files)} NIfTI file(s) to process")
        os.makedirs(args.output, exist_ok=True)
        
        for nifti_path in nifti_files:
            print(f"\nProcessing: {nifti_path}")
            
            volume, affine, original_shape = preprocess_volume(nifti_path)
            
            # Use wrapped version which handles both regular and DataParallel models
            anomaly_mask, diff_map, reconstruction, stats = process_single_volume_wrapped(
                model, volume, device, args.area_threshold, args.anomaly_threshold,
                is_wrapped=is_wrapped
            )
            stats['file'] = os.path.basename(nifti_path)
            all_stats.append(stats)
            num_processed += 1
            
            print(f"  Anomalous voxels: {stats['anomalous_voxels']}")
            print(f"  Anomaly percentage: {stats['anomaly_percentage']:.4f}%")
            
            # Log per-file metrics
            tracker.log_metrics({
                'anomaly_percentage': stats['anomaly_percentage'],
                'anomalous_voxels': stats['anomalous_voxels'],
            }, step=num_processed, prefix='subject')
            
            base_name = os.path.splitext(os.path.basename(nifti_path))[0]
            base_name = base_name.replace('.nii', '')
            save_results(args.output, anomaly_mask, diff_map, reconstruction,
                        original_shape, affine, base_name)
    
    # Calculate summary statistics
    total_time = time.time() - start_time
    avg_anomaly_pct = np.mean([s['anomaly_percentage'] for s in all_stats])
    std_anomaly_pct = np.std([s['anomaly_percentage'] for s in all_stats])
    
    # Log summary metrics
    summary_metrics = {
        'num_subjects': num_processed,
        'avg_anomaly_percentage': avg_anomaly_pct,
        'std_anomaly_percentage': std_anomaly_pct,
        'inference_time_seconds': total_time,
        'seconds_per_subject': total_time / num_processed if num_processed > 0 else 0,
    }
    tracker.log_metrics(summary_metrics, prefix='summary')
    tracker.log_config({'dataset/num_test': num_processed})
    
    # Print summary
    print("\n" + "="*50)
    print("Summary Statistics")
    print("="*50)
    print(f"Total subjects processed: {num_processed}")
    print(f"Average anomaly percentage: {avg_anomaly_pct:.4f}% (±{std_anomaly_pct:.4f})")
    print(f"Total inference time: {total_time:.1f}s ({total_time/num_processed:.2f}s/subject)")
    
    # Save results artifact
    tracker.save_artifact(args.output, 'predictions', f'Inference predictions for {num_processed} subjects')
    
    # Finish tracking
    tracker.finish(
        test_metrics=summary_metrics,
        total_time=total_time,
        generate_notion=True,
    )
    
    print("\nInference complete!")


if __name__ == '__main__':
    main()
