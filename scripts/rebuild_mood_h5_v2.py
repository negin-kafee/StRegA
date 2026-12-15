"""
Rebuild all MOOD-containing H5 files using the corrected MOOD seg from fast_v2/.

Sources:
- MOOD seg (fixed): /project/detectanomaly/datasets/MOOD/fast_v2/<id>/<id>_seg.nii.gz
- IXI seg (unchanged): /project/detectanomaly/training/datasets/<...>/seg/<IXI*_brain_seg*.nii.gz>

Outputs (overwrites after backup -> *_pre_v2.h5):
- mood_3t_seg.h5            (MOOD only, 798)
- mood_ixi_3t_seg.h5        (MOOD + IXI-T1-3T)
- mood_ixi_3t_15t_seg.h5    (MOOD + IXI-T1-3T + IXI-T1-15T)
- mood_ixi_3t_t1t2_seg.h5   (MOOD + IXI-T1-3T + IXI-T2-3T)
"""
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

H5_DIR = Path("/project/detectanomaly/training/h5_strega")
MOOD_FAST_V2 = Path("/project/detectanomaly/datasets/MOOD/fast_v2")
COMPRESSION = 4

JOBS = [
    {
        "out": "mood_3t_seg.h5",
        "src_dir": "/project/detectanomaly/training/datasets/T1_only/MOOD_3T/seg",
    },
    {
        "out": "mood_ixi_3t_seg.h5",
        "src_dir": "/project/detectanomaly/training/datasets/T1_only/MOOD_IXI_3T/seg",
    },
    {
        "out": "mood_ixi_3t_15t_seg.h5",
        "src_dir": "/project/detectanomaly/training/datasets/T1_only/MOOD_IXI_3T_15T/seg",
    },
    {
        "out": "mood_ixi_3t_t1t2_seg.h5",
        "src_dir": "/project/detectanomaly/training/datasets/T1T2_combined/MOOD_IXI_3T_T1T2/seg",
    },
]


def is_mood(name: str) -> bool:
    return "IXI" not in name


def classify(name: str) -> str:
    if "IXI" in name:
        if "T2" in name:
            return "IXI-T2"
        if "T1" in name:
            return "IXI-T1"
        return "IXI"
    return "MOOD"


def resolve_source(f: Path) -> Path:
    """For MOOD files, point at fast_v2/<id>/<id>_seg.nii.gz. For IXI, return as-is."""
    if is_mood(f.name):
        sid = f.name.replace("_seg.nii.gz", "")
        return MOOD_FAST_V2 / sid / f"{sid}_seg.nii.gz"
    return f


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


def rebuild_one(job):
    out_h5 = H5_DIR / job["out"]
    src = Path(job["src_dir"])
    files = sorted(src.glob("*seg*.nii.gz"))
    print(f"\n[{job['out']}] source dir {src}: {len(files)} files")

    # Backup
    backup = out_h5.with_name(out_h5.stem + "_pre_v2.h5")
    if out_h5.exists() and not backup.exists():
        print(f"  backup -> {backup.name}")
        shutil.copy2(out_h5, backup)

    tmp = out_h5.with_suffix(".h5.tmp")
    kept = 0
    dropped = []
    cnt = defaultdict(int)

    with h5py.File(tmp, "w") as h5f:
        for f in tqdm(files, desc=job["out"]):
            real = resolve_source(f)
            if not real.exists():
                dropped.append({"file": f.name, "reason": f"missing:{real}"})
                continue
            vol, err = load_vol(real)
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
            cnt[classify(f.name)] += 1
            kept += 1

        h5f.attrs["total_volumes"] = kept
        h5f.attrs["compression_level"] = COMPRESSION
        h5f.attrs["source_distribution"] = json.dumps(dict(cnt))
        h5f.attrs["format"] = "StRegA-compatible"
        h5f.attrs["description"] = "v2: MOOD seg sourced from fast_v2/ (rescaled-input FAST)"

    tmp.replace(out_h5)
    print(f"  wrote {out_h5.name}  kept={kept}  dropped={len(dropped)}  dist={dict(cnt)}")

    report = H5_DIR / (out_h5.stem + "_v2_report.json")
    report.write_text(json.dumps({
        "output_h5": str(out_h5),
        "src_dir": str(src),
        "n_source": len(files),
        "n_kept": kept,
        "n_dropped": len(dropped),
        "source_distribution": dict(cnt),
        "dropped": dropped[:50],
    }, indent=2))


def main():
    for j in JOBS:
        rebuild_one(j)


if __name__ == "__main__":
    main()
