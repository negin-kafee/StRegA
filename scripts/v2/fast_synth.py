#!/usr/bin/env python
"""v2 — Run FSL FAST on each synth_<pair>_t1.nii.gz and write seg to fast/ subdir.

Uses the same rescale-to-[0,1000] trick as scripts/refast_mood.py (MOOD raw is
already z-score normalised, FAST's intensity model needs positive bright signal).
"""
import os, sys, glob, shutil, subprocess, tempfile
from pathlib import Path
import nibabel as nib
import numpy as np

FSLDIR = '/project/detectanomaly/tools/negin_fslfast/fsl'

def rescale_for_fast(src: Path, dst: Path) -> None:
    img = nib.load(str(src))
    d = img.get_fdata().astype(np.float32)
    brain = d > 0.01
    if not brain.any():
        raise RuntimeError(f'no brain voxels in {src}')
    lo, hi = np.percentile(d[brain], [0.5, 99.5])
    scaled = np.clip((d - lo) / (hi - lo + 1e-8), 0.0, 1.0) * 1000.0
    scaled[~brain] = 0.0
    nib.save(nib.Nifti1Image(scaled.astype(np.float32), img.affine, img.header), str(dst))

def main():
    raw_dir  = Path('/project/detectanomaly/training/repos/StRegA/results_v2/synth_test/raw')
    fast_dir = Path('/project/detectanomaly/training/repos/StRegA/results_v2/synth_test/fast')
    fast_dir.mkdir(parents=True, exist_ok=True)
    inputs = sorted(raw_dir.glob('synth_*_t1.nii.gz'))
    print(f'FAST on {len(inputs)} synth volumes', flush=True)
    for i, src in enumerate(inputs):
        pair = src.name.replace('_t1.nii.gz', '')
        out_seg = fast_dir / f'{pair}_seg.nii.gz'
        if out_seg.is_file():
            print(f'[skip] {pair}', flush=True); continue
        with tempfile.TemporaryDirectory(prefix=f'fast_{pair}_') as tmp:
            tmp = Path(tmp)
            inp = tmp / 'input.nii.gz'
            rescale_for_fast(src, inp)
            env = os.environ.copy()
            env['FSLDIR'] = FSLDIR
            env['PATH']   = f"{FSLDIR}/bin:" + env.get('PATH', '')
            env['FSLOUTPUTTYPE'] = 'NIFTI_GZ'
            cmd = ['fast', '-t', '1', '-n', '3', '-o', str(tmp / pair), str(inp)]
            print(f'[{i+1}/{len(inputs)}] {pair}', flush=True)
            r = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if r.returncode != 0:
                print(f'[ERR] rc={r.returncode}\n{r.stderr[-300:]}', flush=True); continue
            shutil.move(str(tmp / f'{pair}_seg.nii.gz'), str(out_seg))
    print('FAST done', flush=True)

if __name__ == '__main__':
    main()
