"""
Rebuild mood_ixi_3t_t1t2_seg.h5 skipping all-zero / unreadable source NIfTIs.

Source dir: /project/detectanomaly/training/datasets/T1T2_combined/MOOD_IXI_3T_T1T2/seg/
Output:     /project/detectanomaly/training/h5_strega/mood_ixi_3t_t1t2_seg.h5 (overwrites after backup)
"""
import os
import sys
import json
import shutil
import warnings
from pathlib import Path
from collections import defaultdict

import h5py
import numpy as np
import nibabel as nib
from tqdm import tqdm

warnings.filterwarnings("ignore")

SRC_DIRS = [
    # Single source dir containing 1168 files:
    #   MOOD:   *_seg.nii.gz       (798 files)
    #   IXI-T1: *_brain_seg.nii.gz (185 files)
    #   IXI-T2: *_brain_seg_T2.nii.gz (185 files)
    Path("/project/detectanomaly/training/datasets/T1T2_combined/MOOD_IXI_3T_T1T2/seg"),
]
OUT_H5  = Path("/project/detectanomaly/training/h5_strega/mood_ixi_3t_t1t2_seg.h5")
BACKUP  = Path("/project/detectanomaly/training/h5_strega/mood_ixi_3t_t1t2_seg_broken.h5")
REPORT  = Path("/project/detectanomaly/training/h5_strega/regen_mood_ixi_3t_t1t2_report.json")
COMPRESSION = 4


def classify(name: str) -> str:
    n = name
    if "IXI" in n:
        if "T2" in n:
            return "IXI-T2"
        if "T1" in n:
            return "IXI-T1"
        return "IXI"
    return "MOOD"


def load_vol(path: Path):
    try:
        img = nib.load(str(path))
        data = np.asarray(img.get_fdata(), dtype=np.float32)
        if data.ndim == 4:
            data = data[..., 0]
        if data.ndim != 3:
            return None, f"bad_ndim={data.ndim}"
        return data, None
    except Exception as e:
        return None, f"load_error:{e}"


def main():
    files = []
    for d in SRC_DIRS:
        if not d.exists():
            print(f"[regen] WARNING: source dir missing: {d}", file=sys.stderr)
            continue
        # match any "*seg*.nii.gz" file so both naming conventions are picked up
        here = sorted(d.glob("*seg*.nii.gz"))
        print(f"[regen] {d}: {len(here)} files")
        files.extend(here)
    files = sorted(files)
    if not files:
        print("No source files found", file=sys.stderr)
        sys.exit(2)
    print(f"[regen] total source NIfTI files: {len(files)}")

    # Backup existing broken h5
    if OUT_H5.exists() and not BACKUP.exists():
        print(f"[regen] backing up {OUT_H5} -> {BACKUP}")
        shutil.copy2(OUT_H5, BACKUP)

    tmp = OUT_H5.with_suffix(".h5.tmp")
    kept = 0
    dropped = []
    source_counts = defaultdict(int)

    with h5py.File(tmp, "w") as h5f:
        for f in tqdm(files, desc="rebuild"):
            vol, err = load_vol(f)
            if vol is None:
                dropped.append({"file": f.name, "reason": err})
                continue
            if not np.any(vol):
                dropped.append({"file": f.name, "reason": "all_zero"})
                continue
            key = str(kept).zfill(5)
            h5f.create_dataset(
                key, data=vol, dtype=np.float32,
                compression="gzip" if COMPRESSION > 0 else None,
                compression_opts=COMPRESSION if COMPRESSION > 0 else None,
            )
            source_counts[classify(f.name)] += 1
            kept += 1

        h5f.attrs["total_volumes"] = kept
        h5f.attrs["compression_level"] = COMPRESSION
        h5f.attrs["source_distribution"] = json.dumps(dict(source_counts))
        h5f.attrs["format"] = "StRegA-compatible"
        h5f.attrs["description"] = "regen: all-zero / unreadable source files skipped"

    tmp.replace(OUT_H5)
    print(f"[regen] wrote {OUT_H5}  kept={kept}  dropped={len(dropped)}")
    print(f"[regen] source distribution: {dict(source_counts)}")

    report = {
        "source_dirs": [str(p) for p in SRC_DIRS],
        "output_h5": str(OUT_H5),
        "backup": str(BACKUP) if BACKUP.exists() else None,
        "n_source": len(files),
        "n_kept": kept,
        "n_dropped": len(dropped),
        "source_distribution": dict(source_counts),
        "dropped": dropped,
    }
    REPORT.write_text(json.dumps(report, indent=2))
    print(f"[regen] report -> {REPORT}")


if __name__ == "__main__":
    main()
