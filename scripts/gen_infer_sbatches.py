#!/usr/bin/env python
"""Generate all needed inference sbatch scripts for the 8-config matrix.

Modality plan from paper Table 1:
  Config 1 mood_3t                   T1-only -> BraTS T1
  Config 2 mood_ixi_3t               T1-only -> BraTS T1
  Config 3 mood_ixi_3t_15t           T1-only -> BraTS T1
  Config 4 ixi_3t_t2                 T2-only -> BraTS T2 (DONE)
  Config 5 ixi_15t_t2                T2-only -> BraTS T2 (DONE)
  Config 6 ixi_3t_15t_t2             T2-only -> BraTS T2 (DONE)
  Config 7 mood_ixi_3t_t1t2          T1+T2   -> BraTS T1 and T2  (T2 DONE)
  Config 8 mood_ixi_all_t1t2         T1+T2   -> BraTS T1 and T2  (training PENDING)
"""
import os
from pathlib import Path

CKPT_DIR = Path("/project/detectanomaly/training/repos/StRegA/checkpoints")
SCRIPTS_DIR = Path("/project/detectanomaly/training/repos/StRegA/scripts")
H5_DIR = Path("/project/detectanomaly/training/h5_strega")

# (config_label, checkpoint_glob_prefix, modalities_to_test)
CONFIGS = [
    ("mood_3t",              "strega_mood_3t_paperarch_",            ["t1"]),
    ("mood_ixi_3t",          "strega_mood_ixi_3t_paperarch_",        ["t1"]),
    ("mood_ixi_3t_15t",      "strega_mood_ixi_3t_15t_paperarch_",    ["t1"]),
    ("mood_ixi_3t_t1t2",     "strega_mood_ixi_3t_t1t2_paperarch_",   ["t1"]),  # T2 done already
    ("mood_ixi_all_t1t2",    "strega_mood_ixi_all_t1t2_paperarch_",  ["t1","t2"]),
]

def find_best(prefix):
    files = sorted(CKPT_DIR.glob(f"{prefix}*_best.pth.tar"))
    if not files:
        return None
    return files[-1]

TEMPLATE = """#!/bin/bash
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=2:00:00
#SBATCH --job-name=infer_{label}_{mod}
#SBATCH --output=logs/infer_{label}_{mod}_%j.out
#SBATCH --error=logs/infer_{label}_{mod}_%j.err
{deps}
set -euo pipefail
CHECKPOINT="{ckpt}"
INPUT_H5="/project/detectanomaly/training/h5_strega/brats_{mod}_fast.h5"
OUTPUT_DIR="results/fast/{label}_paperarch_brats_{mod}_best"

source /project/detectanomaly/envs/strega-cu118-py311/bin/activate
PYTHON=/project/detectanomaly/envs/strega-cu118-py311/bin/python
cd /project/detectanomaly/training/repos/StRegA
mkdir -p "$OUTPUT_DIR"

$PYTHON scripts/run_inference.py \\
    --input "$INPUT_H5" \\
    --output "$OUTPUT_DIR" \\
    --input_format h5 \\
    --checkpoint "$CHECKPOINT" \\
    --checkpoint_format pth.tar \\
    --fmap_sizes 64 128 256 \\
    --z_dim 256 \\
    --anomaly_threshold 0.01 \\
    --area_threshold 256 \\
    --batch_size 4 \\
    --num_workers 4 \\
    --wandb_mode disabled
"""

written = []
for label, prefix, mods in CONFIGS:
    ckpt = find_best(prefix)
    if ckpt is None:
        ckpt_str = f"checkpoints/{prefix}TBD_best.pth.tar"
        deps = "# placeholder: checkpoint not yet trained"
    else:
        ckpt_str = f"checkpoints/{ckpt.name}"
        deps = ""
    for mod in mods:
        out = SCRIPTS_DIR / f"infer_{label}_paperarch_{mod}.sbatch"
        out.write_text(TEMPLATE.format(label=label, mod=mod, ckpt=ckpt_str, deps=deps))
        written.append(str(out))

print("Wrote", len(written), "sbatch scripts:")
for w in written:
    print("  ", w)
