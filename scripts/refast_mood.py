"""Re-run FSL FAST on MOOD after rescaling pre-normalized MOOD volumes to a
positive T1-like intensity range.

Root cause of old broken segs: MOOD raw is already z-score-normalized and
skull-stripped (range ~[-0.5, 1.1]). FAST's intensity model + bias correction
produced near-uniform discrete class labels (~33/33/33%) even though soft PVE
maps were anatomically correct. Shifting+scaling to [0, 1000] fixes it: pilot
subject went from 34/33/32% to 17.9/36.5/45.6% (CSF/GM/WM).

Usage: refast_mood.py <start_index> <end_index>
  Processes MOOD subjects sorted by filename in [start, end).
"""
import os
import sys
import glob
import shutil
import subprocess
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np


RAW_DIR  = Path("/project/detectanomaly/datasets/MOOD/raw")
OUT_ROOT = Path("/project/detectanomaly/datasets/MOOD/fast_v2")
FSLDIR   = "/project/detectanomaly/tools/negin_fslfast/fsl"


def rescale_for_fast(src: Path, dst: Path) -> None:
    img = nib.load(str(src))
    d = img.get_fdata().astype(np.float32)
    brain = d > 0.01
    if not brain.any():
        raise RuntimeError(f"no brain voxels in {src}")
    lo, hi = np.percentile(d[brain], [0.5, 99.5])
    scaled = np.clip((d - lo) / (hi - lo + 1e-8), 0.0, 1.0) * 1000.0
    scaled[~brain] = 0.0
    nib.save(nib.Nifti1Image(scaled.astype(np.float32), img.affine, img.header),
             str(dst))


def run_fast(subject: str) -> bool:
    out_dir = OUT_ROOT / subject
    final_seg = out_dir / f"{subject}_seg.nii.gz"
    if final_seg.is_file():
        print(f"[skip] {subject} already done", flush=True)
        return True
    out_dir.mkdir(parents=True, exist_ok=True)
    src = RAW_DIR / f"{subject}.nii.gz"
    if not src.is_file():
        print(f"[ERR ] {subject}: raw missing", flush=True)
        return False
    with tempfile.TemporaryDirectory(prefix=f"fast_{subject}_") as tmp:
        tmp = Path(tmp)
        inp = tmp / "input.nii.gz"
        rescale_for_fast(src, inp)
        env = os.environ.copy()
        env["FSLDIR"] = FSLDIR
        env["PATH"]   = f"{FSLDIR}/bin:" + env.get("PATH", "")
        env["FSLOUTPUTTYPE"] = "NIFTI_GZ"
        cmd = ["fast", "-t", "1", "-n", "3", "-o", str(tmp / subject), str(inp)]
        print(f"[run ] {subject}: {' '.join(cmd)}", flush=True)
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"[ERR ] {subject}: FAST rc={r.returncode}\nSTDERR:{r.stderr[-500:]}", flush=True)
            return False
        # Move outputs (everything prefixed with subject) to out_dir.
        for f in tmp.glob(f"{subject}_*"):
            shutil.move(str(f), str(out_dir / f.name))
    print(f"[ok  ] {subject}", flush=True)
    return True


def main():
    if len(sys.argv) != 3:
        print(__doc__); sys.exit(2)
    start = int(sys.argv[1]); end = int(sys.argv[2])
    raws = sorted(RAW_DIR.glob("*.nii.gz"))
    subs = [p.stem.replace(".nii", "") for p in raws]
    total = len(subs)
    subs = subs[start:end]
    print(f"[info] total={total}  processing [{start}:{end}] -> {len(subs)} subjects", flush=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    ok = 0; fail = 0
    for s in subs:
        if run_fast(s): ok += 1
        else: fail += 1
    print(f"[done] ok={ok}  fail={fail}", flush=True)
    sys.exit(0 if fail == 0 else 1)


if __name__ == "__main__":
    main()
