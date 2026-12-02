"""Frozen copy of fbp 0.2.1's fast-backend bookkeeping, the reference for the tests.

Do not edit: the point is that the current code reproduces these results bit for bit.
"""

import numpy as np
import SimpleITK as sitk  # noqa: N813
from numba import njit
from scipy.ndimage import label as ndi_label
from skimage.morphology._util import _offsets_to_raveled_neighbors

from fbp.core.merge import UnionFind
from fbp.core.regions import neighbours4

LEVELS = 255.0


def quantize_prob(prob: np.ndarray) -> np.ndarray:
    """Softmax rounded to 1/255 steps per class, as the uint8 production rasters do."""
    return (np.rint(prob.astype(np.float32) * LEVELS) / LEVELS).astype(np.float32)


def _to_levels(x: np.ndarray, name: str) -> np.ndarray:
    u = np.rint(x * LEVELS)
    if np.abs(x * LEVELS - u).max() > 0.25:  # fp16 error is ~0.06 levels
        raise ValueError(
            f"{name} is not on the 1/255 grid; quantize it with quantize_prob"
        )
    return u.astype(np.uint8)


def h_maxima_itk(image: np.ndarray, h: float, footprint: None = None) -> np.ndarray:
    """``skimage.morphology.h_maxima`` for a [0, 1] surface on the 1/255 grid."""
    if footprint is not None:
        raise ValueError("only the default (full) footprint is supported")
    img = _to_levels(image, "h_maxima input")
    h_lv = int(np.ceil(h * LEVELS - 1e-9))  # residue >= h  <=>  levels >= ceil(h*255)
    if h_lv > int(img.max()) - int(img.min()):
        return np.zeros(img.shape, np.uint8)
    marker = np.clip(img.astype(np.int16) - h_lv, 0, 255).astype(np.uint8)
    f = sitk.ReconstructionByDilationImageFilter()
    f.SetFullyConnected(True)
    # GetArrayFromImage (a copy): a view of the temporary result can be freed under us.
    rec = sitk.GetArrayFromImage(
        f.Execute(sitk.GetImageFromArray(marker), sitk.GetImageFromArray(img))
    )
    return ((img.astype(np.int16) - rec) >= h_lv).astype(np.uint8)


@njit(cache=True)
def _bucket_kernel(img, locs, structure, mask, output):  # noqa: ANN001, ANN202, PLR0912, PLR0915
    cap = max(1024, 4 * locs.shape[0])
    ix = np.empty(cap, np.int64)
    sr = np.empty(cap, np.int64)
    nx = np.full(cap, -1, np.int64)
    head = np.full(256, -1, np.int64)
    tail = np.full(256, -1, np.int64)
    n = 0
    for k in range(locs.shape[0]):
        v = img[locs[k]]
        ix[n] = locs[k]
        sr[n] = locs[k]
        nx[n] = -1
        if head[v] < 0:
            head[v] = n
        else:
            nx[tail[v]] = n
        tail[v] = n
        n += 1
    cur = 0
    while cur < 256:
        e = head[cur]
        if e < 0:
            cur += 1
            continue
        head[cur] = nx[e]
        if head[cur] < 0:
            tail[cur] = -1
        ei, es = ix[e], sr[e]
        if output[ei] and ei != es:
            continue
        lab = output[es]
        diff = False
        if not mask[ei]:
            diff = True
        else:
            for q in range(structure.shape[0]):
                nb = structure[q] + ei
                if mask[nb]:
                    nl = output[nb]
                    if nl != 0 and nl != lab:  # noqa: PLR1714  (numba: keep it scalar)
                        mask[ei] = False
                        diff = True
                        break
        if not diff:
            output[ei] = lab
        for q in range(structure.shape[0]):
            nb = structure[q] + ei
            if not mask[nb] or output[nb]:
                continue
            v = img[nb]
            if v < cur:  # noqa: PLR1730  skimage: cost >= the popping pixel's cost
                v = cur
            if n == cap:
                cap *= 2
                a = np.empty(cap, np.int64)
                a[:n] = ix[:n]
                ix = a
                a = np.empty(cap, np.int64)
                a[:n] = sr[:n]
                sr = a
                a = np.full(cap, -1, np.int64)
                a[:n] = nx[:n]
                nx = a
            ix[n] = nb
            sr[n] = es
            nx[n] = -1
            if head[v] < 0:
                head[v] = n
            else:
                nx[tail[v]] = n
            tail[v] = n
            n += 1


def watershed_bucket(
    image: np.ndarray,
    markers: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    watershed_line: bool = True,
    connectivity: int = 1,
) -> np.ndarray:
    """Skimage's ``watershed(image, markers, mask=mask, watershed_line=True)``.

    For ``image = -surface`` with ``surface`` on the 1/255 grid.
    """
    if not watershed_line or connectivity != 1:
        raise ValueError("only watershed_line=True, connectivity=1 is implemented")
    if markers is None or mask is None:
        raise ValueError("markers and mask are required")
    lv = _to_levels(image + 1.0, "watershed input")  # -(1 - pb) + 1 = pb
    img = np.pad(lv, 1)
    msk = np.pad(mask.astype(bool), 1).ravel()
    out = np.pad(markers.astype(np.int32), 1)
    st = _offsets_to_raveled_neighbors(
        img.shape, np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool), center=(1, 1)
    )
    _bucket_kernel(
        img.ravel(),
        np.flatnonzero(out).astype(np.int64),
        st.astype(np.int64),
        msk,
        out.ravel(),
    )
    return out[1:-1, 1:-1].copy()


def relabel_dense(lab: np.ndarray) -> np.ndarray:
    """Labels remapped to a dense 0..n range, preserving background."""
    _, dense = np.unique(lab, return_inverse=True)
    dense = dense.reshape(lab.shape).astype(np.int32, copy=False)
    if lab.min() != 0:
        dense += 1
    return dense


def drop_low_field(inst: np.ndarray, pf: np.ndarray, min_mean: float) -> np.ndarray:
    """Drop parcels whose mean field probability is under ``min_mean``."""
    labels = inst.ravel()
    total = np.bincount(labels, weights=pf.ravel().astype(np.float64))
    mean = total / np.maximum(np.bincount(labels), 1)
    return np.where(mean[inst] >= min_mean, inst, 0).astype(np.int32, copy=False)


def drop_small(inst: np.ndarray, min_area: int) -> np.ndarray:
    """Remove parcels below ``min_area`` pixels and relabel."""
    if min_area <= 0:
        return inst
    ids, counts = np.unique(inst[inst > 0], return_counts=True)
    small = ids[counts < min_area]
    if not len(small):
        return inst
    out = inst.copy()
    out[np.isin(out, small)] = 0
    dense, _ = ndi_label(out > 0)
    return dense.astype(np.int32, copy=False)


def merge_by_lines(  # noqa: PLR0913, PLR0917
    inst: np.ndarray,
    r: np.ndarray,
    c: np.ndarray,
    pairs: np.ndarray,
    keep: np.ndarray,
    uniq: np.ndarray,
) -> np.ndarray:
    """Union unsupported line pairs and fill the junctions that fully merged.

    ``keep`` is a boolean per entry of ``uniq`` (the sorted, unique
    ``a * base + b`` pair keys of ``pairs``): the union-find merges every pair
    whose key is *not* kept, then a line pixel is filled only when every
    region it touches ended up in the same merged group, so a kept split
    always stays a gap and two parcels are never adjacent.
    """
    valid = pairs[:, 0] > 0
    base = int(inst.max()) + 1
    uf = UnionFind(int(inst.max()))
    for k, k_ok in zip(uniq, keep, strict=True):
        if not k_ok:
            uf.union(int(k // base), int(k % base))
    lut = np.array([uf.find(i) for i in range(int(inst.max()) + 1)], dtype=np.int32)
    merged = lut[inst]
    p = np.pad(inst, 1)
    nbm = lut[neighbours4(p, r, c)]
    mx = nbm.max(axis=1)
    cand = np.where(
        valid & (mx > 0) & ((nbm == mx[:, None]) | (nbm == 0)).all(axis=1), mx, 0
    )
    cand_img = np.zeros_like(merged)
    cand_img[r, c] = cand
    q = np.pad(cand_img, 1)
    nbc = neighbours4(q, r, c)
    conflict = ((nbc != 0) & (nbc != cand[:, None])).any(axis=1)
    keep_px = (cand > 0) & ~conflict
    merged[r[keep_px], c[keep_px]] = cand[keep_px]
    dense, _ = ndi_label(merged > 0)
    return dense.astype(np.int32, copy=False)
