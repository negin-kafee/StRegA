#!/usr/bin/env python
"""Build mood_ixi_all_t1t2_seg.h5 (config 8) from MOOD_IXI_all/seg.

Source dir contains: MOOD T1 (798) + IXI-T1 (581 = 3T+1.5T) + IXI-T2 (504 = 3T+1.5T) = 1883.
"""
import json
import shutil
import warnings
from pathlib import Path

import h5py
import numpy as np
import nibabel as nib

warnings.filterwarnings("ignore")

SRC = Path("/project/detectanomaly/training/datasets/T1T2_combined/MOOD_IXI_all/seg")
OUT = Path("/project/detectanomaly/training/h5_strega/mood_ixi_all_t1t2_seg.h5")
REPORT = Path("/project/detectanomaly/training/h5_strega/mood_ixi_all_t1t2_seg_report.json")
COMP = 4


def classify(name: str) -> str:
    if "IXI" in name:
        return "IXI-T2" if "T2" in name else "IXI-T1"
    return "MOOD"


def main():
    files = sorted(SRC.glob("*seg*.nii.gz"))
    print(f"Found {len(files)} source NIfTIs")
    counts = {"MOOD": 0, "IXI-T1": 0, "IXI-T2": 0}
    skipped = []
    tmp = OUT.with_suffix(".h5.tmp")
    if tmp.exists():
        tmp.unlink()
    n = 0
    with h5py.File(tmp, "w") as h:
        for f in files:
            cat = classify(f.name)
            try:
                v = nib.load(str(f)).get_fdata().astype(np.float32)
                if v.ndim == 4:
                    v = v[..., 0]
                if v.ndim != 3 or v.size == 0 or v.max() == 0:
                    skipped.append([f.name, "empty_or_bad_ndim"])
                    continue
            except Exception as e:
                skipped.append([f.name, f"load_error:{e}"])
                continue
            h.create_dataset(f"{n:05d}", data=v,
                             compression="gzip", compression_opts=COMP)
            counts[cat] += 1
            n += 1
            if n % 100 == 0:
                print(f"  wrote {n}/{len(files)}")
        h.attrs["description"] = "Config 8: MOOD T1 + IXI 3T+1.5T T1+T2 (paper config 8)"
        h.attrs["source_distribution"] = json.dumps(counts)
        h.attrs["total_volumes"] = n
        h.attrs["compression_level"] = COMP
        h.attrs["format"] = "StRegA-compatible"
    shutil.move(str(tmp), str(OUT))
    REPORT.write_text(json.dumps({
        "total_written": n, "counts": counts, "skipped": skipped
    }, indent=2))
    print(f"Done: {n} subjects, counts={counts}, skipped={len(skipped)}")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
