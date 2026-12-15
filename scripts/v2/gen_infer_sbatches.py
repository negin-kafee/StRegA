#!/usr/bin/env python
"""v2 — Generate inference sbatches for the synthetic test set.

We test ALL T1-capable trained models (configs 1, 2, 3, 7, 8) on the synthetic
T1 test volumes. Pure T2-only configs (4, 5, 6) cannot be tested on T1 synth;
to test them we'd need a T2 synth set (future work).
"""
import os
from pathlib import Path

CKPT_DIR = Path('/project/detectanomaly/training/repos/StRegA/checkpoints')
OUT_DIR  = Path('/project/detectanomaly/training/repos/StRegA/scripts/v2')

# (config_label, ckpt_glob_prefix)
CONFIGS = [
    ('cfg1_mood_3t',           'strega_mood_3t_paperarch_'),
    ('cfg2_mood_ixi_3t',       'strega_mood_ixi_3t_paperarch_'),
    ('cfg3_mood_ixi_3t_15t',   'strega_mood_ixi_3t_15t_paperarch_'),
    ('cfg7_mood_ixi_3t_t1t2',  'strega_mood_ixi_3t_t1t2_paperarch_'),
    ('cfg8_mood_ixi_all_t1t2', 'strega_mood_ixi_all_t1t2_paperarch_'),
]

TPL = """#!/bin/bash
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=2:00:00
#SBATCH --job-name=v2_infer_{label}
#SBATCH --output=logs/v2_infer_{label}_%j.out
#SBATCH --error=logs/v2_infer_{label}_%j.err
set -euo pipefail
CHECKPOINT="checkpoints/{ckpt}"
INPUT_H5="/project/detectanomaly/training/repos/StRegA/results_v2/synth_test/synth_t1_fast.h5"
OUTPUT_DIR="results_v2/{label}_synth"

PY=/project/detectanomaly/envs/strega-cu118-py311/bin/python
cd /project/detectanomaly/training/repos/StRegA
mkdir -p "$OUTPUT_DIR"

$PY scripts/run_inference.py \\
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

echo '== Eval =='
$PY scripts/v2/eval_synth.py --results_dir "$OUTPUT_DIR" \\
    --out_csv "$OUTPUT_DIR/dice_per_subject.csv"
"""

def find_best(prefix):
    files = sorted(CKPT_DIR.glob(f'{prefix}*_best.pth.tar'))
    return files[-1].name if files else None

written = []
for label, prefix in CONFIGS:
    ckpt = find_best(prefix)
    if ckpt is None:
        print(f'SKIP {label}: no checkpoint found')
        continue
    p = OUT_DIR / f'infer_{label}_synth.sbatch'
    p.write_text(TPL.format(label=label, ckpt=ckpt))
    written.append(p)
print(f'Wrote {len(written)}:')
for p in written: print(' ', p)
