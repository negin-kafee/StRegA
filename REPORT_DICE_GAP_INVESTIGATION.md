# StRegA Reproduction — Investigation of the Dice Gap (21 Apr – 29 Apr 2026)

**Author:** Negin Kafee
**Repository:** `/project/detectanomaly/training/repos/StRegA`
**Reference paper:** Chatterjee et al., *StRegA: Unsupervised Anomaly Detection in Brain MRIs using a Compact Context-encoding Variational Autoencoder*, Computers in Biology and Medicine, 2022. DOI: [10.1016/j.compbiomed.2022.106093](https://doi.org/10.1016/j.compbiomed.2022.106093).

---

## 1. Goal

Close the gap between the paper's reported Dice scores and our reproductions. The paper (Tables 1 & 2) evaluates on **three distinct test sets**:

| Test set | Paper Dice (T1) | Paper Dice (T2) | Our reproduction | Description |
|---|---|---|---|---|
| BraTS (raw, real tumours) | 0.531 ± 0.112 | **0.642 ± 0.101** | ~0.18–0.24 | Real clinical BraTS volumes — main "clinical" benchmark |
| Synthetic Anomalous Data | **0.723 ± 0.134** | 0.859 ± 0.112 | **0.082** (cfg7, T1) | BraTS tumours pasted onto healthy MOOD (paper Sec 3.3.1) |
| MOOD Toy Data | 0.737 | 0.856 | not yet evaluated | MOOD challenge's own toy anomalies |

**Both gaps are real:** raw-BraTS gap ≈ 0.30–0.40, synthetic gap ≈ 0.64. The synthetic gap is larger even though the synthetic set is *easier* (same contrast/distribution as training), which is strong evidence the model itself is under-trained.

---

## 2. What we ran

### 2.1 Eight-configuration matrix (v1)

We retrained / re-inferred the cceVAE under the paper architecture across eight training-data configurations to test whether dataset composition explains the gap.

| Cfg | Training data | Modalities | # vols |
|---|---|---|---|
| 1 | MOOD | T1 | 798 |
| 2 | MOOD + IXI 3T | T1 | 983 |
| 3 | MOOD + IXI 3T + IXI 1.5T | T1 | 1379 |
| 4 | IXI 1.5T | T2 | 581 |
| 5 | IXI 3T | T2 | 185 |
| 6 | IXI 3T + IXI 1.5T | T2 | 766 |
| 7 | MOOD + IXI 3T | T1+T2 | 1168 |
| 8 | MOOD + IXI 3T + IXI 1.5T | T1+T2 | 1883 (in training) |

Architecture (paper-faithful): cceVAE2D, fmap=(64,128,256), z_dim=256, ~28 M params, PReLU, batch normalization, residual connections.

### 2.2 Soumick's binary-mask sanity check

Verified across all 13 result directories that `*_anomaly_mask.nii.gz` files contain only `{0.0, 1.0}` (passes); `*_diff_map.nii.gz` is correctly continuous.

### 2.3 Tumour-visibility check

Confirmed tumour pastes are visible to FAST: in tumour region, voxel labels change from {bg 14 %, CSF 10 %, GM 28 %, WM 48 %} (healthy) to {bg 0 %, CSF 4 %, GM 12 %, WM 84 %} after paste+FAST. 53.5 % of voxels in the tumour region change label vs only 7.6 % brain-wide → tumours **are** visible at the segmentation-map level.

### 2.4 Paper-protocol synthetic test set (v2)

The paper reports results on **both** raw BraTS *and* a separate **synthetic anomalous test set** built by pasting BraTS tumours onto held-out healthy MOOD volumes (paper Sec 3.3.1, Eq. 15). Our v1 work targeted the raw-BraTS row only; we added v2 to also reproduce the synthetic-set row, because:

- the synthetic set has **identical contrast and resolution** to the training data (only the lesion is foreign),
- it is therefore the *easiest* test, and an underperforming model should fail there in a more interpretable way,
- the paper itself reports much higher numbers on synthetic (0.723 / 0.859) than on raw BraTS (0.531 / 0.642), so it isolates model quality from the contrast-shift problem of clinical data.

We built a v2 pipeline isolated under `results_v2/` and `scripts/v2/`:

1. **`build_synth_test.py`** — picks 20 last-alphabetical MOOD volumes + 20 random-seed BraTS subjects, computes `M = B · S`, normalizes M to [0,1], resizes M to MOOD shape (256³), and synthesises `A' = A + M`. Outputs `synth_<mood_id>__<brats_id>_t1.nii.gz` + `_gt.nii.gz` + manifest.
2. **`fast_synth.py`** — runs FSL FAST -t 1 -n 3 with the same rescale-to-1000 preprocessing as for training.
3. **`pack_synth_h5.py`** — packs FAST seg outputs into `synth_t1_fast.h5`.
4. **`eval_synth.py`** — per-volume Dice with both post-processed binary mask (`dice_post`) and an Otsu-free threshold sweep on `diff_map` (`dice_best`).
5. **`gen_infer_sbatches.py`** + 5 sbatch files — run inference for cfg1/2/3/7/8 on the v2 synth test set with paper-arch flags.

### 2.5 Five-item paper-protocol audit

| # | Paper says | Our pipeline does | Status |
|---|---|---|---|
| 1 | FAST 4 classes (bg/CSF/GM/WM) | Same | ✅ match |
| 2 | Evaluate on **both** raw BraTS *and* synthetic (MOOD+BraTS paste) | v1 had only raw BraTS | ⚠️ → added v2 to also cover synthetic |
| 3 | Dataset-wide zero-mean unit-variance | Per-slice (x−min)/max | ❌ not yet fixed |
| 4 | tio augmentation (BiasField, Noise σ∈[0,0.25], Gamma γ∈[−0.3,+0.3], Ghosting [4,10], Flip, Affine±35°, Rotation±15°) | **No augmentation at all** | ❌ not yet fixed |
| 5 | 256×256 axial bilinear slices | Same | ✅ match |

### 2.6 PVE-input hypothesis (ruled out)

We initially hypothesised the paper might feed FAST's continuous partial-volume (PVE) maps to the network rather than the categorical seg map. After a careful re-read of Sec 3.2.1 ("the segmentation mask was normalised…", four classes, Figs. 4/9/10/11 showing categorical color-mapped slices), we concluded the paper uses the **same categorical {0,1,2,3} input** we use. Hypothesis rejected.

### 2.7 Reconstruction-failure visualization (key diagnostic)

Built `scripts/v2/viz_diff.py` and ran on cfg7's best v2 subject (slice with the largest GT). Findings:

- Input: blocky FAST seg with values {0,1,2,3}.
- Reconstruction: **smooth grey-scale field** that ignores the categorical structure entirely.
- Diff map mean inside GT = 0.0385 vs mean outside-GT-in-brain = −0.003 — only marginally different.
- Hottest diff-map activation is in a **frontal lobe patch unrelated to the tumour**.
- |reconstruction − input/3| mean = 0.105 → not identity, but still far from useful.

**Interpretation:** the cceVAE is reconstructing a smooth average field; it does not model the categorical tissue structure tightly enough for the missing/extra "tumour" patch to register as a strong residual. Without the augmentation pipeline forcing it to denoise/de-bias/de-rotate, identity-like collapse on simple categorical inputs is the path of least resistance during training.

---

## 3. Results so far

### 3.1 v2 synthetic test (paper-protocol, T1 only, 20 volumes) — COMPLETE

| Config | Train vols | Mean Dice (post-proc) | Median | Best subject | vs Paper 0.723 |
|---|---|---|---|---|---|
| cfg1 mood_3t | 798 | 0.0821 | 0.0767 | 0.182 | −0.641 |
| cfg2 mood_ixi_3t | 983 | 0.0838 | 0.0748 | 0.185 | −0.639 |
| cfg3 mood_ixi_3t_15t | 1379 | 0.0788 | 0.0720 | 0.183 | −0.644 |
| cfg7 mood_ixi_3t_t1t2 | 1168 | 0.0835 | 0.0719 | 0.199 | −0.640 |
| cfg8 mood_ixi_all_t1t2 | 1883 | 0.0811 | 0.0793 | 0.179 | −0.642 |

**Key observation:** going from 798 → 1883 training volumes (2.4×) leaves Dice essentially unchanged (0.082 → 0.081). The bottleneck is **not** data quantity.

### 3.2 v1 raw-BraTS — COMPLETE (10 configs)

| Config | Threshold | Slice Dice | Vol Dice | AUROC | Large-Dice |
|---|---|---|---|---|---|
| ixi_15t_t2 (T2) | 0.34 | 0.212 | 0.177 | 0.753 | 0.417 |
| ixi_3t_15t_t2 (T2) | 0.28 | 0.220 | 0.168 | 0.720 | 0.411 |
| ixi_3t_t2 (T2) | 0.36 | 0.120 | 0.165 | 0.794 | 0.399 |
| mood_3t (T1) | 0.06 | 0.102 | 0.130 | 0.829 | 0.313 |
| mood_ixi_3t_15t (T1) | 0.05 | 0.155 | 0.119 | 0.821 | 0.313 |
| mood_ixi_3t (T1) | 0.09 | 0.162 | 0.131 | 0.734 | 0.335 |
| mood_ixi_3t_t1t2 (T1) | 0.13 | 0.151 | 0.127 | 0.784 | 0.325 |
| **mood_ixi_3t_t1t2 (T2)** | **0.31** | **0.229** | **0.184** | 0.797 | 0.434 |
| mood_ixi_all_t1t2 paperarch (T2) | 0.23 | 0.208 | 0.163 | 0.813 | 0.376 |
| mood_ixi_all_oldarch (T1) | 0.05 | 0.133 | 0.106 | 0.705 | 0.287 |
| mood_ixi_all_oldarch (T2) | 0.19 | 0.168 | 0.145 | 0.727 | 0.350 |

**Best raw-BraTS volume Dice: 0.184** (`mood_ixi_3t_t1t2`, T2, cfg7). Paper reports 0.642 on the same protocol → **gap = 0.46**. Adding more training data (cfg8) does not help on raw BraTS either.

### 3.3 v3 paper-faithful (z-score + tio augmentation) — COMPLETE

v3 cfg1 (mood_3t, paper-arch, dataset-wide z-score, full TorchIO augmentation per paper Sec 3.2.1, 70 epochs) completed training in **1 d 6 h 05 m**. Inference + eval at the *best* checkpoint (≈ epoch 60, val_loss = 0.147) on the same 20 v2 synth pairs:

| Run | Mean Dice | Median | Best | vs Paper 0.723 |
|---|---|---|---|---|
| v2 cfg1 (no aug, per-slice min/max norm) | 0.0821 | 0.077 | 0.182 | −0.641 |
| **v3 cfg1 (paper aug + dataset-wide z-score)** | **0.0838** | 0.073 | **0.182** | **−0.639** |
| Paper target (synthetic, T1) | **0.723** | — | — | — |

**Δ = +0.0017 Dice.** Augmentation + dataset-wide z-score together produce **no measurable improvement.**

---

## 4. Diagnosis (updated 29 Apr — augmentation + normalization RULED OUT)

The gap is consistent across **both** evaluation protocols:
- raw BraTS: paper 0.531 / 0.642  vs  ours ~0.18–0.23
- synthetic: paper 0.723 / 0.859  vs  ours 0.08

After the v3 experiment, the gap is **not** due to (all ✅ ruled out):
- Wrong architecture (paper-faithful cceVAE2D, fmap=(64,128,256), z=256, BN+residual+PReLU)
- Data quantity (cfg1 → cfg8: 798 → 1883 volumes ⇒ Δ Dice ≈ 0)
- Wrong test protocol (we evaluate on **both** raw BraTS *and* the synthetic Sec 3.3.1 protocol)
- Non-binary masks (Soumick's check passes)
- Tumour invisibility (53.5 % of FAST labels change inside GT)
- PVE vs categorical input (paper uses categorical {0,1,2,3} same as us)
- **Missing data augmentation** — *previously suspected; ruled out by v3*
- **Per-slice min/max normalization** — *previously suspected; ruled out by v3*

The gap therefore **must be inside the model / loss / inference pipeline.** The most plausible remaining causes are:

1. **CE-branch implementation.** ceVAE has a context-encoding (denoising) branch whose loss is added to the standard ELBO. The paper sets `ce_factor = 0.5` but does not specify the noise model used to corrupt the input during the CE branch. If our CE-noise function is too weak (or applied to the wrong tensor), the network behaves like a vanilla VAE that can identity-reconstruct the segmentation map — exactly what `viz_diff.py` shows.
2. **Loss weighting / KL term.** Paper sets `β = 0.01`. We pass `β = 0.01` as a flag but the actual weight applied to the KL term inside `engine.train_step` should be re-verified against the original ceVAE reference implementation.
3. **Diff-map computation at inference.** The paper says "the reconstruction difference is computed by subtracting the model's output from its input" (Sec 3.2.2). We need to confirm we are not (a) using the CE branch at test time, (b) accidentally normalizing the diff before Otsu, or (c) computing |x − x̂| on the *normalized* tensor instead of the original.
4. **Otsu thresholding scope.** Paper applies Otsu *per-slice*. Our `inference.detect_anomalies` should be checked for whether it does so or applies a single global threshold.

**Reconstruction-failure visualization (Sec 2.7) is the strongest cue:** the network produces a smooth grey field instead of the categorical {0,1,2,3} input, even after 70 epochs of paper-faithful augmentation. A correctly-trained ceVAE should over-fit identity on healthy slices and *fail* identity on tumour slices; ours fails identity on **both**. That points squarely at the loss / CE-branch.

---

## 5. Action: paper-faithful pipeline (v3)

Built and submitted a fully isolated v3 pipeline to test the augmentation + normalization hypothesis without disturbing existing v1/v2 results.

### 5.1 Files

| Path | Purpose |
|---|---|
| `scripts/v3/compute_norm_stats.py` | Compute dataset-wide mean/std from a training H5 (random subsampling) |
| `scripts/v3/run_training_v3.py` | Training with z-score normalization + paper's tio pipeline + 70 epochs (paper) |
| `scripts/v3/inference_v3.py` | Inference with z-score normalization (brain mask preserved from pre-norm volume) |
| `scripts/v3/run_inference_v3.py` | CLI wrapper (loads norm stats from JSON) |
| `scripts/v3/train_cfg1_v3.sbatch` | Train cfg1 v3 → infer on v2 synth set → eval Dice |

### 5.2 Augmentation pipeline (paper-exact)

```python
intensity:  RandomBiasField(coeffs=0.5, order=3, p=0.5)
            RandomNoise(std ∈ U[0, 0.25], p=0.5)
            RandomGamma(log_γ ∈ U[-0.3, +0.3], p=0.5)
            RandomGhosting(n_ghosts ∈ U[4, 10], p=0.3)
spatial:    RandomFlip(axes=(0,1), p=0.5)
            RandomAffine(degrees=35, NN interp, p=0.5)
            RandomAffine(degrees=15, NN interp, p=0.5)   # rotation per paper
```

### 5.3 Normalization

For mood_3t the dataset-wide stats are mean = 0.479, std = 0.988 (across 418 M voxels sampled). Replaces the per-slice `(x−min)/max` everywhere in train + inference.

### 5.4 Hyperparameters (paper)

`Adam, lr = 1e-4, batch = 64, epochs = 70, ce_factor = 0.5, β = 0.01, fmap = (64,128,256), z_dim = 256`.

### 5.5 Status — COMPLETE

- Norm-stats file written: `/project/detectanomaly/training/h5_strega/mood_3t_seg.h5.norm_stats.json` (mean = 0.479, std = 0.988).
- SLURM job 35871226 (`v3_train_cfg1`) **COMPLETED** in 1 d 6 h 05 m on a single V100 (~26 min/epoch × 70 epochs).
- Best val_loss = 0.147 reached around epoch 60 then plateaued.
- Inference + Dice eval (job 36019786 `v3_eval_early`) completed in 7 m 42 s.
- **Result: mean Dice 0.0838 on the 20-pair v2 synth test set — i.e. statistically the same as the no-augmentation cfg1 v2 result (0.0821).**

### 5.6 Augmentation audit vs paper Sec 3.2.1

| # | Paper specification | v3 implementation | Match |
|---|---|---|---|
| 1 | Bias field, poly coeffs max=0.5, order=3 | `RandomBiasField(coefficients=0.5, order=3, p=0.5)` | ✅ |
| 2 | Gaussian noise, std ∈ U[0, 0.25] | `RandomNoise(std=(0.0, 0.25), p=0.5)` | ✅ |
| 3 | Random gamma, γ ∈ U[−0.3, +0.3] | `RandomGamma(log_gamma=(-0.3, 0.3), p=0.5)` | ⚠️ interpretation (TorchIO uses log_γ) |
| 4 | Ghosting, n_ghosts ∈ U[4, 10] | `RandomGhosting(num_ghosts=(4, 10), p=0.3)` | ✅ |
| 5 | Horizontal + vertical flip | `RandomFlip(axes=(0, 1), p=0.5)` | ✅ |
| 6 | Affine [−35°, +35°], NN interp | `RandomAffine(degrees=35, image_interpolation='nearest', p=0.5)` | ✅ |
| 7 | Rotation [−15°, +15°] | `RandomAffine(degrees=15, image_interpolation='nearest', p=0.5)` | ✅ |

Only two judgment calls remain:
- **Gamma parameterization**: the paper's literal `γ ∈ [−0.3, +0.3]` is mathematically invalid for `x^γ` (negative γ undefined for x ≥ 0); TorchIO's `log_γ ∈ [−0.3, 0.3]` ⇒ γ ∈ [0.74, 1.35] is the standard interpretation. Effect is negligible.
- **Per-transform probability `p`**: the paper does **not** specify per-transform probabilities; we default to `p=0.5`. If the paper used `p=1.0`, every image gets every artefact → stronger augmentation. Worth a single sanity run, but unlikely to close a 0.64 Dice gap on its own.

---

## 6. Decision matrix — RESOLVED

| v3 cfg1 Dice | Interpretation | Next step |
|---|---|---|
| ≥ 0.5 | Augmentation + normalization were the gap | Roll v3 to cfg2/3/7/8 |
| 0.15 – 0.5 | Partial improvement, more components matter | Audit ce-branch impl, KL-weight schedule, GECO settings |
| **≤ 0.15** ← **OUR RESULT (0.084)** | **Gap is structural** (CE-branch, loss formulation, or undocumented detail) | **Re-derive from author's GitHub history; consider direct contact with first author** |

We landed on the third row. The next investigation phase therefore moves *inside* the model and the loss.

---

## 7. Standing questions / risks

- **Schedule risk:** GPU queue is saturated with cfg8 + the v3 job. Expected first v3 Dice ≈ 24 h from now.
- **Optimism in v2 test set:** the 20 MOOD volumes used for v2 synth are part of cfg1's training set (we never split them out). This biases v2 toward easier reconstruction → if cfg1 v3 still scores low this is conservative evidence of a real failure.
- **Reproducibility risk:** the paper's GitHub repo `soumickmj/StRegA` was last updated 5 months ago (Pipeline.ipynb + DEMO.md) but does not include training scripts — we are inferring the augmentation implementation from the textual description. Possible mismatch.

---

## 8. Files of record

- v2 per-subject Dice CSVs: `results_v2/cfg{1,2,3,7,8}_*_synth/dice_per_subject.csv`
- v2 visualization (cfg7 best subject): `results_v2/viz_cfg7_best.png`
- v1 final summary table: tail of `logs/metrics_all_8configs_*.out`
- v1 cfg8 raw-BraTS metrics: `results/fast/mood_ixi_all_t1t2_paperarch_brats_{t1,t2}_best/metrics_summary.csv`
- v3 norm stats: `/project/detectanomaly/training/h5_strega/mood_3t_seg.h5.norm_stats.json` (mean=0.479, std=0.988)
- v3 best ckpt: `checkpoints_v3/v3_cfg1_mood_3t_20260427_200322_best.pth.tar`
- v3 training log: `logs/v3_train_cfg1_35871226.out`
- v3 early eval: `results_v3/cfg1_mood_3t_synth_EARLY/dice_per_subject.csv` and `logs/v3_eval_early_36019786.out`

---

## 9. Next investigation phase (29 Apr → onward)

Given that augmentation + normalization both produced negligible effect, the next concrete steps are:

1. **Audit `engine.py` and `inference.py`** against the original ceVAE reference implementation (Zimmerer et al., 2018):
   - confirm CE-branch noise function and how the CE-branch loss is combined with the ELBO,
   - verify the actual coefficient applied to the KL term (β = 0.01 vs annealing/GECO),
   - verify diff-map computation uses raw `x` and `x̂` on the *original* (un-normalized) tensors,
   - verify Otsu thresholding is per-slice, not global.
2. **Sanity run with `p = 1.0` augmentation** (single ablation, not a full grid) to remove the only paper-ambiguous knob.
3. **Reach out** to first author `soumickmj` for the missing CE-noise / training-loop code if the audit doesn't reveal a clear bug.

---

*Generated 27 Apr 2026 — last updated 29 Apr 2026.*
