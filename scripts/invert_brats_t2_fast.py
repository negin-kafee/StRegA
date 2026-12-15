#!/usr/bin/env python
"""Create brats_t2_fast_inverted.h5: FAST label permutation 1<->3 (2 unchanged, 0 unchanged).
Tests the hypothesis that brats_t2_fast.h5 was made with `fast -t 1` on T2 (so c1=WM),
while the VAE expects c1=CSF (which is how training data was labelled)."""
import h5py, numpy as np, sys, time

SRC = "/project/detectanomaly/training/h5_strega/brats_t2_fast.h5"
DST = "/project/detectanomaly/training/h5_strega/brats_t2_fast_inverted.h5"

t0 = time.time()
with h5py.File(SRC, "r") as fs, h5py.File(DST, "w") as fd:
    # copy attrs
    for k, v in fs.attrs.items():
        fd.attrs[k] = v
    fd.attrs["label_inversion"] = "s in {1,2,3} -> 4-s; 0 unchanged"
    fd.attrs["parent"] = SRC

    keys = sorted(fs.keys())
    print(f"inverting {len(keys)} volumes...", flush=True)
    for i, k in enumerate(keys):
        d = fs[k][()]
        # 0->0, 1->3, 2->2, 3->1
        out = np.zeros_like(d)
        out[d == 1] = 3
        out[d == 2] = 2
        out[d == 3] = 1
        fd.create_dataset(k, data=out.astype(d.dtype), compression="gzip",
                          compression_opts=4)
        if (i+1) % 50 == 0:
            print(f"  {i+1}/{len(keys)}  ({time.time()-t0:.0f}s)", flush=True)

print(f"done. {time.time()-t0:.0f}s")
print(f"wrote {DST}")
