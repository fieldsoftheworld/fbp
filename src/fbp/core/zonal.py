"""Per-label sums over a label image and co-registered rasters, in one pass, no copies.

``label_stats`` adds up, for every label, its pixel count, the sum of its pixel rows and
columns, the sum of each band of a full-resolution stack (such as uint8 class scores),
and per-pixel statistics of coarser rasters (such as slope or a water mask on a grid
``factor`` times coarser). The numpy way, ``np.bincount`` per statistic, first copies
the labels to int64 and builds a float64 weight image for each one, which on a dense
40k x 40k tile holds several GB at once.

Pixels are taken in row-major order and each sum is accumulated in float64, which is
what ``np.bincount(labels, weights)`` does, so the results are the same to the bit.
"""

from typing import Literal, NamedTuple

import numpy as np

try:
    from numba import njit
except ImportError as e:
    raise ImportError("label_stats needs numba: pip install 'ftw-fbp[fast]'") from e

_OPS = {"sum": 0, "ge": 1, "gt": 2}
_F32_MAX = float(np.finfo(np.float32).max)


class Stat(NamedTuple):
    """One per-label sum over a coarse layer.

    ``op`` is ``"sum"`` (sum of values), ``"ge"`` or ``"gt"`` (count of pixels whose
    value is ``>=`` or ``>`` ``threshold``). With ``nan_to_num`` the value goes through
    ``np.nan_to_num`` (float32 limits) first; otherwise a NaN propagates into a sum and
    never passes a threshold.
    """

    layer: int
    op: Literal["sum", "ge", "gt"] = "sum"
    threshold: float = 0.0
    nan_to_num: bool = False


class Layers(NamedTuple):
    """Coarse rasters packed into one float32 buffer by ``pack_layers``."""

    buf: np.ndarray  # float32, every raster flattened back to back
    start: np.ndarray  # int64 offset of each raster in ``buf``
    shape: np.ndarray  # int64 (m, 2) rows and columns of each raster
    factor: np.ndarray  # int64 grid factor of each raster


def pack_layers(layers: tuple[tuple[np.ndarray, int], ...]) -> Layers:
    """Pack ``(raster, factor)`` pairs for ``label_stats``, once per tile.

    Each raster is copied as float32 (bool, integer and float32 values are exact). The
    rasters are coarse, so the buffer is small next to the label image.
    """
    shape = np.array([r.shape for r, _ in layers], np.int64).reshape(-1, 2)
    sizes = shape[:, 0] * shape[:, 1]
    start = (np.cumsum(sizes) - sizes).astype(np.int64)
    buf = np.empty(int(sizes.sum()), np.float32)
    for (r, _), s0, size in zip(layers, start, sizes, strict=True):
        buf[s0 : s0 + size] = np.asarray(r).ravel()
    factor = np.array([f for _, f in layers], np.int64)
    if (factor < 1).any():
        raise ValueError("layer factors must be >= 1")
    return Layers(buf, start, shape, factor)


@njit(cache=True)
def _stat_value(v, op, thr, nan):  # noqa: ANN001, ANN202
    if nan:
        if np.isnan(v):
            v = 0.0
        elif np.isinf(v):
            v = _F32_MAX if v > 0 else -_F32_MAX
    if op == 0:
        return v
    if op == 1:
        return 1.0 if v >= thr else 0.0
    return 1.0 if v > thr else 0.0


@njit(cache=True)
def _stats_kernel(  # noqa: ANN202, PLR0913, PLR0917, PLR0912
    lab,  # noqa: ANN001
    r0,  # noqa: ANN001
    c0,  # noqa: ANN001
    fine,  # noqa: ANN001
    div,  # noqa: ANN001
    buf,  # noqa: ANN001
    start,  # noqa: ANN001
    shape,  # noqa: ANN001
    factor,  # noqa: ANN001
    s_layer,  # noqa: ANN001
    s_op,  # noqa: ANN001
    s_thr,  # noqa: ANN001
    s_nan,  # noqa: ANN001
    cnt,  # noqa: ANN001
    acc,  # noqa: ANN001
):
    n = cnt.shape[0]
    nf = fine.shape[0]
    ns = s_layer.shape[0]
    nl = start.shape[0]
    w = lab.shape[1]
    col = np.empty((nl, w), np.int64)  # layer column under each label column
    for m in range(nl):
        for j in range(w):
            col[m, j] = min((c0 + j) // factor[m], shape[m, 1] - 1)
    # Each stat's per-pixel contribution along the current label row. A layer row covers
    # ``factor`` label rows, so this is refilled only when that layer's row changes.
    val = np.zeros((w, ns), np.float64)
    cur = np.full(nl, -1, np.int64)
    for i in range(lab.shape[0]):
        for m in range(nl):
            row = min((r0 + i) // factor[m], shape[m, 0] - 1)
            if row == cur[m]:
                continue
            cur[m] = row
            b0 = start[m] + row * shape[m, 1]
            for s in range(ns):
                if s_layer[s] != m:
                    continue
                for j in range(w):
                    val[j, s] = _stat_value(
                        np.float64(buf[b0 + col[m, j]]), s_op[s], s_thr[s], s_nan[s]
                    )
        for j in range(w):
            k = lab[i, j]
            if k <= 0:
                continue
            if k >= n:
                return k
            cnt[k] += 1
            acc[k, 0] += i
            acc[k, 1] += j
            for b in range(nf):
                acc[k, 2 + b] += fine[b, i, j] / div
            for s in range(ns):
                acc[k, 2 + nf + s] += val[j, s]
    return 0


def label_stats(  # noqa: PLR0913
    labels: np.ndarray,
    n: int,
    *,
    fine: np.ndarray | None = None,
    fine_div: float = 1.0,
    layers: Layers | tuple[tuple[np.ndarray, int], ...] = (),
    stats: tuple[Stat, ...] = (),
    offset: tuple[int, int] = (0, 0),
) -> tuple[np.ndarray, np.ndarray]:
    """Per-label pixel count and float64 sums of labels ``1..n-1`` (``<= 0`` skipped).

    Returns ``count`` (int64, ``n``) and ``sums`` (float64, ``(2 + k + len(stats), n)``)
    whose rows are: the sum of pixel rows, the sum of pixel columns (both in ``labels``
    coordinates), ``fine[b] / fine_div`` for each of the ``k`` bands of ``fine``, and
    one row per ``Stat``.

    ``fine`` is a ``(k, h, w)`` stack aligned with ``labels``. ``layers`` are
    ``(raster, factor)`` pairs: pixel ``(r, c)`` of ``labels`` reads
    ``raster[(r0 + r) // factor, (c0 + c) // factor]``, clamped to the raster's last
    row/column, where ``offset = (r0, c0)`` places ``labels`` inside the grid the layers
    cover (a window of a tile, say). Values are read as float32. Pass
    ``pack_layers(...)`` to pack the layers once per tile instead of on every call.
    Labels must be ``< n``.
    """
    if labels.ndim != 2:
        raise ValueError(f"labels must be 2-D, got shape {labels.shape}")
    if fine is None:
        fine = np.zeros((0, 1, 1), np.uint8)
    elif fine.shape[1:] != labels.shape:
        raise ValueError(f"fine {fine.shape} does not match labels {labels.shape}")
    if not isinstance(layers, Layers):
        layers = pack_layers(layers)
    for s in stats:
        if not 0 <= s.layer < len(layers.start):
            raise ValueError(f"{s} refers to a layer that was not given")
    s_layer = np.array([s.layer for s in stats], np.int64)
    s_op = np.array([_OPS[s.op] for s in stats], np.int64)
    s_thr = np.array([s.threshold for s in stats], np.float64)
    s_nan = np.array([s.nan_to_num for s in stats], np.bool_)
    count = np.zeros(n, np.int64)
    sums = np.zeros(
        (n, 2 + fine.shape[0] + len(stats)), np.float64
    )  # one row per label
    bad = _stats_kernel(
        labels,
        int(offset[0]),
        int(offset[1]),
        fine,
        float(fine_div),
        *layers,
        s_layer,
        s_op,
        s_thr,
        s_nan,
        count,
        sums,
    )
    if bad:
        raise ValueError(f"label {bad} is not < n = {n}")
    return count, np.ascontiguousarray(sums.T)
