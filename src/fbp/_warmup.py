"""Compile the numba kernels before worker processes start."""

import numpy as np


def warmup(prob_dtype: type | np.dtype = np.uint8) -> None:
    """Compile (or load from numba's disk cache) every kernel a BoundaryVote tile uses.

    Call it in the parent process before starting a worker pool. A kernel compiled
    inside a worker leaves that worker's memory at its first window's high-water mark
    for the rest of its life (one global-ftw-2e tile: 8.8 GB peak with a cold cache,
    5.0 GB warm). Compiled here, the cache is on disk and each worker only loads it.

    numba compiles one version per argument dtype and memory layout, so ``prob_dtype``
    should be the dtype of the probabilities passed to the method (uint8 levels or
    float16/float32 softmax). Labels are int32, as ``run_windowed`` returns them, and
    ``label_stats`` is warmed with a uint8 ``fine`` stack and packed layers.
    """
    from fbp.core.fast_morph import label_sums  # noqa: PLC0415  (optional extra)
    from fbp.core.zonal import Stat, label_stats, pack_layers  # noqa: PLC0415
    from fbp.methods import FTW_2E  # noqa: PLC0415
    from fbp.windowed import run_windowed  # noqa: PLC0415

    # Two fields split by a boundary line: enough for every BoundaryVote stage to run.
    u8 = np.zeros((2, 96, 96), np.uint8)
    u8[0, 6:44, 6:90], u8[0, 52:90, 6:90], u8[1, 45:51, :] = 200, 190, 230
    prob = np.stack([255 - u8[0] - u8[1], u8[0], u8[1]]).astype(np.float32)
    dtype = np.dtype(prob_dtype)
    prob = prob.astype(dtype) if dtype.kind in "iu" else (prob / 255).astype(dtype)
    seg = prob.argmax(0).astype(np.uint8)
    inst = run_windowed(FTW_2E, seg, prob, pixel_area_m2=100.0, core=48, halo=8)

    # Whole windows (C-contiguous) and crops of them (strided) are separate signatures.
    n = int(inst.max()) + 1
    pf, packed = prob[1], pack_layers(((np.zeros((6, 6), np.float32), 16),))
    for lab in (inst[:, :80].copy(), inst[:, :80]):
        for w in (pf[:, :80].copy(), pf[:, :80]):
            label_sums(lab, w, n)
        for fine in (u8[:, :, :80].copy(), u8[:, :, :80]):
            label_stats(
                lab,
                n,
                fine=fine,
                fine_div=255.0,
                layers=packed,
                stats=(Stat(0), Stat(0, "gt", 0.0, nan_to_num=True)),
            )
