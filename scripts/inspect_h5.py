#!/usr/bin/env python
"""
HDF5 Inspection Script for StRegA

This script prints the structure, keys, shapes, and data types of HDF5 files
to help understand the format needed for training and inference.

Usage:
    python scripts/inspect_h5.py /path/to/your_file.h5
    python scripts/inspect_h5.py /path/to/ixi.h5 /path/to/mood.h5 /path/to/brats.h5
"""

import argparse
import sys
import h5py
import numpy as np


def get_dtype_str(dataset):
    """Get a human-readable string for the dataset dtype."""
    return str(dataset.dtype)


def get_shape_str(dataset):
    """Get a human-readable string for the dataset shape."""
    return str(dataset.shape)


def inspect_h5_recursive(group, prefix="", max_depth=5, current_depth=0, max_samples=3):
    """
    Recursively inspect HDF5 groups and datasets.
    
    Args:
        group: HDF5 group or file object
        prefix: Current path prefix for printing
        max_depth: Maximum recursion depth
        current_depth: Current depth level
        max_samples: Maximum number of items to show at each level
    """
    if current_depth > max_depth:
        print(f"{prefix}... (max depth reached)")
        return
    
    items = list(group.keys())
    total_items = len(items)
    
    for idx, key in enumerate(items[:max_samples]):
        item = group[key]
        item_path = f"{prefix}/{key}" if prefix else key
        
        if isinstance(item, h5py.Group):
            print(f"📁 {item_path}/ (Group with {len(item.keys())} items)")
            inspect_h5_recursive(item, item_path, max_depth, current_depth + 1, max_samples)
        elif isinstance(item, h5py.Dataset):
            shape_str = get_shape_str(item)
            dtype_str = get_dtype_str(item)
            
            # Get value range if numerical
            try:
                if item.size > 0 and np.issubdtype(item.dtype, np.number):
                    # Sample a small portion for large datasets
                    if item.size > 10000:
                        sample = item[tuple(slice(0, min(100, s)) for s in item.shape)]
                        min_val = np.nanmin(sample)
                        max_val = np.nanmax(sample)
                        range_str = f"[{min_val:.4f}, {max_val:.4f}] (sampled)"
                    else:
                        data = item[()]
                        min_val = np.nanmin(data)
                        max_val = np.nanmax(data)
                        range_str = f"[{min_val:.4f}, {max_val:.4f}]"
                else:
                    range_str = "N/A"
            except Exception as e:
                range_str = f"Error: {e}"
            
            print(f"📄 {item_path}: shape={shape_str}, dtype={dtype_str}, range={range_str}")
    
    if total_items > max_samples:
        remaining = total_items - max_samples
        print(f"   ... and {remaining} more items at this level")


def inspect_h5_file(filepath):
    """
    Inspect an HDF5 file and print its structure.
    
    Args:
        filepath: Path to the HDF5 file
    """
    print("=" * 80)
    print(f"Inspecting: {filepath}")
    print("=" * 80)
    
    try:
        with h5py.File(filepath, 'r') as f:
            # Basic info
            print(f"\n📊 Top-level keys: {list(f.keys())}")
            print(f"📊 Number of top-level items: {len(f.keys())}")
            
            # Check for common HDF5 attributes
            if f.attrs:
                print(f"\n📋 File attributes:")
                for attr_name, attr_val in f.attrs.items():
                    print(f"   {attr_name}: {attr_val}")
            
            print("\n📂 Structure:")
            print("-" * 40)
            inspect_h5_recursive(f)
            
            # Detailed analysis of first dataset found
            print("\n📈 First dataset detailed analysis:")
            print("-" * 40)
            first_dataset = find_first_dataset(f)
            if first_dataset:
                path, ds = first_dataset
                print(f"Path: {path}")
                print(f"Shape: {ds.shape}")
                print(f"Dtype: {ds.dtype}")
                print(f"Size (bytes): {ds.nbytes:,}")
                print(f"Chunks: {ds.chunks}")
                print(f"Compression: {ds.compression}")
                
                # Analyze dimensions
                if len(ds.shape) >= 3:
                    print(f"\nDimension interpretation (assuming 3D medical image):")
                    dims = ds.shape
                    if len(dims) == 3:
                        print(f"  Possible formats:")
                        print(f"    (D, H, W) = ({dims[0]}, {dims[1]}, {dims[2]}) - Depth/Slices first")
                        print(f"    (H, W, D) = ({dims[0]}, {dims[1]}, {dims[2]}) - Depth/Slices last")
                    elif len(dims) == 4:
                        print(f"  Possible formats:")
                        print(f"    (N, D, H, W) = {dims} - Batch, Depth, Height, Width")
                        print(f"    (N, H, W, D) = {dims} - Batch, Height, Width, Depth")
                        print(f"    (C, D, H, W) = {dims} - Channel, Depth, Height, Width")
            else:
                print("No datasets found in file.")
                
    except Exception as e:
        print(f"❌ Error reading {filepath}: {e}")
        return False
    
    print("\n")
    return True


def find_first_dataset(group, max_depth=10):
    """
    Find the first dataset in an HDF5 group recursively.
    
    Args:
        group: HDF5 group or file
        max_depth: Maximum search depth
    
    Returns:
        Tuple of (path, dataset) or None
    """
    if max_depth <= 0:
        return None
    
    for key in group.keys():
        item = group[key]
        if isinstance(item, h5py.Dataset):
            return (key, item)
        elif isinstance(item, h5py.Group):
            result = find_first_dataset(item, max_depth - 1)
            if result:
                path, ds = result
                return (f"{key}/{path}", ds)
    return None


def compare_h5_formats(filepaths):
    """
    Compare the structure of multiple HDF5 files.
    
    Args:
        filepaths: List of paths to HDF5 files
    """
    print("\n" + "=" * 80)
    print("FORMAT COMPARISON SUMMARY")
    print("=" * 80)
    
    summaries = []
    
    for filepath in filepaths:
        try:
            with h5py.File(filepath, 'r') as f:
                top_keys = list(f.keys())[:5]
                first_ds = find_first_dataset(f)
                
                summary = {
                    'file': filepath.split('/')[-1],
                    'top_keys': top_keys,
                    'num_top_keys': len(f.keys()),
                    'first_dataset': first_ds[1].shape if first_ds else None,
                    'first_dtype': str(first_ds[1].dtype) if first_ds else None,
                    'structure': 'flat' if first_ds and '/' not in first_ds[0] else 'nested'
                }
                summaries.append(summary)
        except Exception as e:
            summaries.append({
                'file': filepath.split('/')[-1],
                'error': str(e)
            })
    
    # Print comparison table
    print(f"\n{'File':<30} {'Top Keys':<30} {'First Shape':<20} {'Dtype':<15} {'Structure':<10}")
    print("-" * 105)
    
    for s in summaries:
        if 'error' in s:
            print(f"{s['file']:<30} ERROR: {s['error']}")
        else:
            top_keys_str = str(s['top_keys'])[:28]
            shape_str = str(s['first_dataset']) if s['first_dataset'] else 'N/A'
            print(f"{s['file']:<30} {top_keys_str:<30} {shape_str:<20} {s['first_dtype'] or 'N/A':<15} {s['structure']:<10}")


def print_expected_format():
    """Print the expected HDF5 format for StRegA."""
    print("\n" + "=" * 80)
    print("EXPECTED HDF5 FORMAT FOR StRegA")
    print("=" * 80)
    
    print("""
StRegA supports two HDF5 formats:

1. IXI Format (flat structure):
   ├── 00000    -> 3D array (D, H, W) or (H, W, D)
   ├── 00001    -> 3D array
   ├── 00002    -> 3D array
   └── ...

2. MOOD Format (region-based structure):
   ├── brain/
   │   ├── 00000    -> 3D array (D, H, W) or (H, W, D)
   │   ├── 00001    -> 3D array
   │   └── ...
   └── abnormal_mask/  (optional, for validation)
       ├── 00000    -> 3D binary mask
       └── ...

Key requirements:
- Keys should be zero-padded to 5 digits (e.g., '00000', '00001')
- Each dataset should be a 3D numpy array representing a volume
- Expected slice size: 256x256 (model will crop/pad if different)
- Data type: float32 or float64 recommended
""")


def main():
    parser = argparse.ArgumentParser(
        description='Inspect HDF5 files for StRegA training/inference',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python scripts/inspect_h5.py /path/to/ixi.h5
    python scripts/inspect_h5.py /path/to/ixi.h5 /path/to/mood.h5 --compare
    python scripts/inspect_h5.py --show-expected
        """
    )
    parser.add_argument('files', nargs='*', help='HDF5 file(s) to inspect')
    parser.add_argument('--compare', action='store_true', 
                        help='Show comparison table for multiple files')
    parser.add_argument('--show-expected', action='store_true',
                        help='Show expected HDF5 format for StRegA')
    
    args = parser.parse_args()
    
    if args.show_expected:
        print_expected_format()
        return
    
    if not args.files:
        parser.print_help()
        print("\nError: Please provide at least one HDF5 file to inspect.")
        sys.exit(1)
    
    # Inspect each file
    for filepath in args.files:
        inspect_h5_file(filepath)
    
    # Show comparison if requested
    if args.compare and len(args.files) > 1:
        compare_h5_formats(args.files)


if __name__ == '__main__':
    main()
