"""Integer versions of the two scikit-image calls that dominate BoundaryVote's runtime.

On 5,120 x 5,120 production windows, ``h_maxima`` and ``watershed`` take 92% of
BoundaryVote's time. When the surface is on the 1/255 grid of the uint8 probability
rasters, both can run on integer levels.

``h_maxima_itk`` uses ITK grayscale reconstruction by dilation. It gives the same
result as scikit-image, checked on 5k and 9k windows, and runs about 10x faster on one
thread. ``watershed_bucket`` floods with a bucket queue in O(N) under scikit-image's
rules. Marker pixels of equal cost leave the queue in scan order rather than heap
order, so the lines move only at exact ties (99.99% of pixels agree).

Both reject surfaces that are not on the 1/255 grid. ``quantize_prob`` rounds a float
softmax onto it, which is what storing it as uint8 does. ``Method(fast=True)`` does
both.

Peak memory matters as much as speed here, because it sets how many workers fit on a
node. Float surfaces are turned into levels in row blocks rather than through full-size
float temporaries, ``h_maxima_levels`` and ``watershed_levels`` take uint8 levels
directly, and the flood queue keeps only live entries.
"""

import numpy as np

try:
    import SimpleITK as sitk  # noqa: N813  (the package's own conventional alias)
    from numba import njit
except ImportError as e:
    raise ImportError(
        "fast=True needs the fast backend: pip install 'ftw-fbp[fast]'"
    ) from e
from skimage.morphology._util import _offsets_to_raveled_neighbors

LEVELS = 255.0


def quantize_prob(prob: np.ndarray) -> np.ndarray:
    """Softmax rounded to 1/255 steps per class, as the uint8 production rasters do."""
    out = prob.astype(np.float32)  # always a copy; the rounding below runs in place
    out *= LEVELS
    np.rint(out, out=out)
    out /= LEVELS
    return out


_ROWS = 512  # row block for float -> level conversion (no full-size float copies)


def _to_levels(
    x: np.ndarray,
    name: str,
    offset: float = 0.0,
    *,
    mask: np.ndarray | None = None,
    negate: bool = False,
) -> np.ndarray:
    """``rint(((-x if negate else x) * mask + offset) * 255)`` as uint8.

    Refuses values off the 1/255 grid. Works in row blocks, so the float temporaries
    are a few MB rather than several copies of the image; the arithmetic on each pixel
    is the same as on the whole array.
    """
    out = np.empty(x.shape, np.uint8)
    rows = x.reshape(-1, x.shape[-1]) if x.ndim > 1 else x.reshape(1, -1)
    mrows = None if mask is None else mask.reshape(rows.shape)
    orows = out.reshape(rows.shape)
    for r0 in range(0, rows.shape[0], _ROWS):
        y = rows[r0 : r0 + _ROWS]
        if negate:
            y = -y
        if mrows is not None:
            y = y * mrows[r0 : r0 + _ROWS]
        if offset:
            y = y + offset
        y = y * LEVELS
        u = np.rint(y)
        y -= u
        if np.abs(y, out=y).max(initial=0) > 0.25:  # fp16 error is ~0.06 levels
            raise ValueError(
                f"{name} is not on the 1/255 grid; quantize it with quantize_prob"
            )
        orows[r0 : r0 + _ROWS] = u
    return out


def h_maxima_levels(img: np.ndarray, h_lv: int) -> np.ndarray:
    """h-maxima of a uint8 level image, ``h_lv`` levels deep (uint8 0/1)."""
    if h_lv > int(img.max()) - int(img.min()):
        return np.zeros(img.shape, np.uint8)
    marker = np.subtract(img, h_lv, dtype=np.int16)
    np.clip(marker, 0, 255, out=marker)
    f = sitk.ReconstructionByDilationImageFilter()
    f.SetFullyConnected(True)
    # GetArrayFromImage (a copy): a view of the temporary result can be freed under us.
    rec = sitk.GetArrayFromImage(
        f.Execute(
            sitk.GetImageFromArray(marker.astype(np.uint8)),
            sitk.GetImageFromArray(img),
        )
    )
    del marker
    np.subtract(img, rec, out=rec)  # reconstruction <= img, so this cannot wrap
    return (rec >= h_lv).view(np.uint8)


def h_maxima_itk(image: np.ndarray, h: float, footprint: None = None) -> np.ndarray:
    """``skimage.morphology.h_maxima`` for a [0, 1] surface on the 1/255 grid."""
    if footprint is not None:
        raise ValueError("only the default (full) footprint is supported")
    img = _to_levels(image, "h_maxima input")
    return h_maxima_levels(img, h_levels(h))


def h_levels(h: float) -> int:
    """Seed depth in levels: residue >= h  <=>  levels >= ceil(h * 255)."""
    return int(np.ceil(h * LEVELS - 1e-9))


# The flood queue. Every entry's source is a marker pixel, whose label never changes,
# so an entry stores (pixel, label) as int32; marker entries store -label, which keeps
# scikit-image's "skip a pixel already labelled unless it is its own marker" test.
# Each level's FIFO is a chain of fixed-size chunks, and drained chunks are reused, so
# the queue holds only live entries (it used to keep every push, 24 bytes each).
# Pop order -- lowest level first, FIFO within a level -- is the same as before.
CH = 4096


@njit(cache=True)
def _grow(a, n):  # noqa: ANN001, ANN202
    b = np.empty(n, a.dtype)
    b[: a.shape[0]] = a
    return b


@njit(cache=True)
def _bucket_kernel(img, locs, structure, mask, output):  # noqa: ANN001, ANN202, PLR0912, PLR0915
    nch = 64
    cix = np.empty(nch * CH, np.int32)
    clb = np.empty(nch * CH, np.int32)
    cnext = np.full(nch, -1, np.int32)
    free = -1
    used = 0
    hc = np.full(256, -1, np.int32)
    hp = np.zeros(256, np.int32)
    tc = np.full(256, -1, np.int32)
    tp = np.zeros(256, np.int32)
    nq = structure.shape[0]
    # initial marker entries, scan order
    for k in range(locs.shape[0]):
        i = locs[k]
        v = img[i]
        c = tc[v]
        if c < 0 or tp[v] == CH:
            if free >= 0:
                nc = free
                free = cnext[free]
            else:
                if used == nch:
                    nch *= 2
                    cix = _grow(cix, nch * CH)
                    clb = _grow(clb, nch * CH)
                    cn = np.full(nch, -1, np.int32)
                    cn[:used] = cnext[:used]
                    cnext = cn
                nc = used
                used += 1
            cnext[nc] = -1
            if c < 0:
                hc[v] = nc
                hp[v] = 0
            else:
                cnext[c] = nc
            tc[v] = nc
            tp[v] = 0
            c = nc
        cix[c * CH + tp[v]] = i
        clb[c * CH + tp[v]] = -output[i]
        tp[v] += 1
    cur = 0
    while cur < 256:
        c = hc[cur]
        if c < 0:
            cur += 1
            continue
        if c == tc[cur] and hp[cur] == tp[cur]:  # level drained: release its last chunk
            cnext[c] = free
            free = c
            hc[cur] = -1
            tc[cur] = -1
            cur += 1
            continue
        if hp[cur] == CH:  # head chunk consumed, move to the next one
            nxt = cnext[c]
            cnext[c] = free
            free = c
            hc[cur] = nxt
            hp[cur] = 0
            c = nxt
        e = c * CH + hp[cur]
        hp[cur] += 1
        ei = cix[e]
        lb = clb[e]
        if lb < 0:
            lab = -lb
        else:
            if output[ei]:
                continue
            lab = lb
        diff = False
        if not mask[ei]:
            diff = True
        else:
            for q in range(nq):
                nb = structure[q] + ei
                if mask[nb]:
                    nl = output[nb]
                    if nl != 0 and nl != lab:  # noqa: PLR1714
                        mask[ei] = False
                        diff = True
                        break
        if not diff:
            output[ei] = lab
        for q in range(nq):
            nb = structure[q] + ei
            if not mask[nb] or output[nb]:
                continue
            v = img[nb]
            if v < cur:  # noqa: PLR1730
                v = cur
            c = tc[v]
            if c < 0 or tp[v] == CH:
                if free >= 0:
                    nc = free
                    free = cnext[free]
                else:
                    if used == nch:
                        nch *= 2
                        cix = _grow(cix, nch * CH)
                        clb = _grow(clb, nch * CH)
                        cn = np.full(nch, -1, np.int32)
                        cn[:used] = cnext[:used]
                        cnext = cn
                    nc = used
                    used += 1
                cnext[nc] = -1
                if c < 0:
                    hc[v] = nc
                    hp[v] = 0
                else:
                    cnext[c] = nc
                tc[v] = nc
                tp[v] = 0
                c = nc
            cix[c * CH + tp[v]] = nb
            clb[c * CH + tp[v]] = lab
            tp[v] += 1
    return used


def watershed_levels(
    lv: np.ndarray, markers: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """Bucket-queue flood of the uint8 level image ``lv`` from ``markers`` in ``mask``.

    ``lv`` is the cost (low floods first): for ``image = -surface`` it is
    ``rint((image + 1) * 255)``. Returns int32 labels with 0 on the watershed lines.
    """
    img = np.pad(lv, 1)
    if img.size >= 2**31:
        raise ValueError("image too large for int32 pixel indices")
    msk = np.pad(mask.astype(bool, copy=False), 1).ravel()
    out = np.pad(markers.astype(np.int32, copy=False), 1)
    st = _offsets_to_raveled_neighbors(
        img.shape, np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool), center=(1, 1)
    )
    _bucket_kernel(
        img.ravel(),
        np.flatnonzero(out).astype(np.int32),
        st.astype(np.int32),
        msk,
        out.ravel(),
    )
    return out[1:-1, 1:-1]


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
    return watershed_levels(_to_levels(image, "watershed input", 1.0), markers, mask)


@njit(cache=True)
def _label_sums_kernel(inst, w, total, count):  # noqa: ANN001, ANN202
    for i in range(inst.shape[0]):
        for j in range(inst.shape[1]):
            k = inst[i, j]
            total[k] += w[i, j]
            count[k] += 1


def label_sums(
    inst: np.ndarray, w: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """Per-label float64 sum of ``w`` and pixel count, labels ``0..n-1``, no copies.

    Adds each label's pixels in scan order in float64, as ``np.bincount`` does.
    """
    total = np.zeros(n, np.float64)
    count = np.zeros(n, np.int64)
    _label_sums_kernel(np.atleast_2d(inst), np.atleast_2d(w), total, count)
    return total, count


@njit(cache=True)
def _owned_kernel(lab, edges, cnt, sr, sc, touch):  # noqa: ANN001, ANN202, PLR0913, PLR0917
    h, w = lab.shape
    top, bottom, left, right = edges
    for i in range(h):
        row_edge = (top and i == 0) or (bottom and i == h - 1)
        for j in range(w):
            k = lab[i, j]
            if k <= 0:
                continue
            cnt[k] += 1
            sr[k] += i
            sc[k] += j
            if row_edge or (left and j == 0) or (right and j == w - 1):
                touch[k] = True


def owned_sums(
    lab: np.ndarray, n: int, edges: tuple[bool, bool, bool, bool]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per label ``0..n-1``: pixel count, row and column sums, and edge contact.

    ``edges`` says which of the top, bottom, left and right rows/columns count. One pass
    with no copies; the float64 sums add each label's pixels in scan order, as
    ``np.bincount`` does.
    """
    cnt = np.zeros(n, np.int64)
    sr = np.zeros(n, np.float64)
    sc = np.zeros(n, np.float64)
    touch = np.zeros(n, np.bool_)
    _owned_kernel(lab, np.array(edges, np.bool_), cnt, sr, sc, touch)
    return cnt, sr, sc, touch
