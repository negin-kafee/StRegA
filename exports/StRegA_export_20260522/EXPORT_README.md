# StRegA ESMRMB 2026 Export Bundle

Date: 2026-05-22
Repo: /project/detectanomaly/training/repos/StRegA
Pipeline: StRegA (paper-faithful) — FAST 4-class tissue input -> ceVAE -> clamp(>0.2->1) -> per-subject Otsu in 256-frame -> area-opening (min_area=256) -> brain-mask gating -> nearest-resize to native (240,240,D).
Threshold for binary mask: paper post-processing (clamp+Otsu); evaluation uses the resulting binary masks directly.
Test set: BraTS 2020 Training (346 subjects, T2).
GT source: /project/detectanomaly/training/h5_strega/brats_tumor_gt.h5

## Contents

### per_volume_dice/
Per-volume Dice CSVs (one per config). Columns: `subject_id, has_tumour, volume_dice, slice_dice_median`.
`subject_id` is the real BraTS folder name (e.g. `BraTS20_Training_00149`).

### qualitative/setB_BraTS_00149/
Qualitative predictions for subject `BraTS20_Training_00149`, slice 62 (native axial index).
- Per config dir (B01..B10): `slice062.npz` (anomaly_map, binary_pred, gt_mask, native_shape, score_frame_shape, slice_index),
  `slice062_anomaly_heatmap.png` (viridis), `slice062_pred_binary.png` (gray).
- `_shared/slice062_gt.png`: ground-truth tumour mask for this slice.

## Config table (rows B1-B10, matching all_models_unified_2_2.xlsx)

| Row | Config | Description | Source .scores.h5 |
|-----|--------|-------------|-------------------|
| B01 | cfg1   | MOOD->T1                    | results/paper_full/cfg1/strega.scores.h5 |
| B02 | cfg2   | MOOD+IXI-3T->T1             | results/paper_full/cfg2/strega.scores.h5 |
| B03 | cfg3   | MOOD+IXI-3T-1.5T->T1        | results/paper_full/cfg3/strega.scores.h5 |
| B04 | cfg4   | IXI-3T->T2                  | results/paper_full/cfg4/strega.scores.h5 |
| B05 | cfg5   | IXI-1.5T->T2                | results/paper_full/cfg5/strega.scores.h5 |
| B06 | cfg6   | IXI-3T-1.5T->T2             | results/paper_full/cfg6/strega.scores.h5 |
| B07 | cfg7   | MOOD+IXI-3T-T1T2->T2        | results/paper_full/cfg7/strega.scores.h5 |
| B08 | cfg8   | MOOD+IXI-3T-T1T2->T1        | results/paper_full/cfg8/strega.scores.h5 |
| B09 | cfg9   | MOOD+IXI-all-T1T2->T1       | results/paper_full/cfg9/strega.scores.h5 |
| B10 | cfg10  | MOOD+IXI-all-T1T2->T2       | results/paper_full/cfg10/strega.scores.h5 |

## Reproducibility
- Env: /project/detectanomaly/envs/strega-cu118-py311
- Export script: scripts/export_esmrmb_bundle.py
- Sbatch wrapper: scripts/export_esmrmb_bundle.sbatch (job 37456647, cpuq, 00:13:38)
- Subject->h5 key mapping: `sorted(os.listdir('/project/detectanomaly/datasets/BraTS/raw'))[i]` -> key `f'{i:05d}'`.
  `BraTS20_Training_00149` -> h5 key `00051`.

## Notes
- Metric script (per-volume Dice) is computed in this exporter directly on the paper-faithful binary masks stored in `.scores.h5` under key `mask`, nearest-resized to native (240,240). The aggregated mean-Dice (e.g. 0.351 for cfg6) was verified with Soumick's `compute_metrics_soumick.py` at threshold=0.5 (see results/paper_full_soumick_mask/).
