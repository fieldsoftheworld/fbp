"""Run a method over a large raster in overlapping windows without seam artifacts.

The raster is cut into ``core`` x ``core`` windows, each processed with ``halo``
pixels of context on every side. An instance is kept by the window whose core holds
its pixel centroid, so small instances are never duplicated. A field wider than
about two halos that crosses a core boundary is seen truncated by both windows, and
each copy's centroid can land in its own core. Such copies are merged into one
instance when they overlap by at least ``merge_frac`` of the smaller copy and at
least one of them touches its window edge. Instances from one window never overlap;
remaining conflicts between windows go to the window whose core holds the pixel.

Only one window of the inputs is in memory at a time, and the labels are int32 and
relabelled in row strips, so a 40,032 x 40,032 raster needs the 6.4 GB label array
plus one window's working memory.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from fbp.methods.base import Method


class Sliceable(Protocol):
    """An object with a shape whose numpy-style slices are arrays."""

    @property
    def shape(self) -> tuple[int, ...]:
        """Array shape."""
        ...

    def __getitem__(self, key: tuple[slice, ...]) -> np.ndarray:
        """A numpy array of the sliced part."""
        ...


@dataclass(frozen=True)
class _Window:
    """Core ``[r0, r1) x [c0, c1)`` inside window ``[wr0, wr1) x [wc0, wc1)``."""

    r0: int
    r1: int
    c0: int
    c1: int
    wr0: int
    wr1: int
    wc0: int
    wc1: int


def _spans(size: int, core: int, halo: int) -> Iterator[tuple[int, int, int, int]]:
    """(core start, core stop, window start, window stop) along one axis."""
    for c0 in range(0, size, core):
        c1 = min(size, c0 + core)
        yield c0, c1, max(0, c0 - halo), min(size, c1 + halo)


class _Instances:
    """Union-find over global instance ids with pixel counts (id 0 is background)."""

    def __init__(self) -> None:
        self.parent = [0]
        self.area = [0]
        self.touch = [False]

    def add(self, touch: bool) -> int:
        self.parent.append(len(self.parent))
        self.area.append(0)
        self.touch.append(touch)
        return len(self.parent) - 1

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> int:
        a, b = sorted((self.find(a), self.find(b)))
        if a != b:
            self.parent[b] = a
            self.area[a] += self.area[b]
            self.touch[a] = self.touch[a] or self.touch[b]
        return a

    def root_table(self) -> np.ndarray:
        """Root of every id so far, as int32 (pointer jumping; ``parent`` is untouched).

        Ids never reach 2**31: each is one parcel copy and a raster has far fewer.
        """
        p = np.asarray(self.parent, np.int32)
        while True:
            q = p[p]
            if np.array_equal(q, p):
                return p
            p = q

    def roots(self, ids: np.ndarray, rows: int = 512) -> np.ndarray:
        """Root of every id in ``ids`` (any shape), int32.

        A lookup in ``root_table``, a 2-D ``ids`` in row blocks so the int64 index copy
        ``take`` makes covers ``rows`` rows at a time. This was ``np.unique`` with
        ``return_inverse``, a sort of the whole window per call.
        """
        table = self.root_table()
        if ids.ndim != 2:
            return np.take(table, ids)
        out = np.empty(ids.shape, np.int32)
        for r in range(0, ids.shape[0], rows):
            out[r : r + rows] = np.take(table, ids[r : r + rows])
        return out


def run_windowed(
    method: Method,
    segmentation: np.ndarray | Sliceable,
    probabilities: np.ndarray | Sliceable,
    *,
    pixel_area_m2: float,
    core: int = 8192,
    halo: int = 512,
    merge_frac: float = 0.1,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Run ``method`` over overlapping windows and return int32 labels, 0 = background.

    ``core`` is the window stride and ``halo`` the context added on each side. Two
    copies of a field from different windows become one instance when they overlap
    by at least ``merge_frac`` of the smaller copy.

    ``segmentation`` (H, W) and ``probabilities`` (3, H, W) can be arrays or any objects
    with ``.shape`` whose numpy-style slices are arrays, such as a reader of raster
    windows, so the whole raster never has to be in memory. ``out`` is an optional
    (H, W) int32 array or memmap that receives the labels and is returned.
    """
    h, w = segmentation.shape
    if out is None:
        out = np.zeros((h, w), np.int32)
    elif out.shape != (h, w) or out.dtype != np.int32:
        raise ValueError(
            f"out must be int32 of shape {(h, w)}, got {out.dtype} {out.shape}"
        )
    else:
        out[...] = 0
    inst = _Instances()
    for r0, r1, wr0, wr1 in _spans(h, core, halo):
        for c0, c1, wc0, wc1 in _spans(w, core, halo):
            win = _Window(r0, r1, c0, c1, wr0, wr1, wc0, wc1)
            rows, cols = slice(wr0, wr1), slice(wc0, wc1)
            lab = method(
                segmentation[rows, cols],
                probabilities[:, rows, cols],
                pixel_area_m2=pixel_area_m2,
            )
            if lab.any():
                _place(out, inst, lab, win, merge_frac)
    _relabel(out, inst)
    return out


def _relabel(out: np.ndarray, inst: _Instances, rows: int = 1024) -> None:
    """Replace each id in ``out`` by the rank of its root among the roots present."""
    strips = range(0, out.shape[0], rows)
    present = np.zeros(len(inst.parent), bool)
    for r in range(0, out.shape[0], rows // 4):
        present[out[r : r + rows // 4]] = True
    ids = np.flatnonzero(present)  # the sorted ids in out, as np.unique gave them
    roots = inst.root_table()[ids].astype(np.int64)
    lut = np.zeros(len(inst.parent), np.int32)
    lut[ids] = np.searchsorted(np.unique(roots), roots)
    for r in strips:
        out[r : r + rows] = lut[out[r : r + rows]]


def _owned(
    lab: np.ndarray, win: _Window, shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per local label: owned by this window, touches a window edge, pixel count."""
    n = int(lab.max()) + 1
    # window edges that are not raster edges
    edges = (win.wr0 > 0, win.wr1 < shape[0], win.wc0 > 0, win.wc1 < shape[1])
    try:
        from fbp.core.fast_morph import owned_sums  # noqa: PLC0415  (optional extra)
    except ImportError:
        cnt, sr, sc, touch = _owned_sums_numpy(lab, n, edges)
    else:
        cnt, sr, sc, touch = owned_sums(lab, n, edges)
    safe = np.maximum(cnt, 1)
    cy = sr / safe + win.wr0
    cx = sc / safe + win.wc0
    own = (cnt > 0) & (cy >= win.r0) & (cy < win.r1) & (cx >= win.c0) & (cx < win.c1)
    own[0] = False
    return own, touch, cnt


def _owned_sums_numpy(
    lab: np.ndarray, n: int, edges: tuple[bool, bool, bool, bool]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``fast_morph.owned_sums`` without the fast backend (int64 and float64 copies)."""
    m = lab > 0
    idx = lab[m]
    rr, cc = np.nonzero(m)
    edge = np.zeros(lab.shape, bool)
    edge[0, :] |= edges[0]
    edge[-1, :] |= edges[1]
    edge[:, 0] |= edges[2]
    edge[:, -1] |= edges[3]
    touch = np.bincount(lab[edge & m], minlength=n) > 0
    return (
        np.bincount(idx, minlength=n),
        np.bincount(idx, rr, n),
        np.bincount(idx, cc, n),
        touch,
    )


def _match(
    inst: _Instances,
    new: np.ndarray,
    old: np.ndarray,
    stats: tuple[np.ndarray, np.ndarray, np.ndarray],
    merge_frac: float,
) -> np.ndarray:
    """Global id for each owned local label: a merged existing instance or a new one."""
    own, touch, cnt = stats
    gid = np.zeros(len(own), np.int64)
    hit = old > 0
    if hit.any():
        # (local, root) pairs as one int64 key: sorted keys are the pairs in the
        # lexicographic order np.unique(axis=1) gave, without its structured-array sort
        loc_ids = new[hit].astype(np.int64)
        root_ids = inst.roots(old[hit]).astype(np.int64)
        span = int(np.max(root_ids)) + 1
        keys, overlap = np.unique(loc_ids * span + root_ids, return_counts=True)
        pairs = zip((keys // span).tolist(), (keys % span).tolist(), strict=True)
        for (loc, g), ov in zip(pairs, overlap.tolist(), strict=True):
            root = inst.find(g)
            smaller = min(int(cnt[loc]), inst.area[root])
            if ov >= merge_frac * smaller and (touch[loc] or inst.touch[root]):
                gid[loc] = inst.union(int(gid[loc]), root) if gid[loc] else root
    for loc in np.nonzero(own)[0]:
        if gid[loc] == 0:
            gid[loc] = inst.add(bool(touch[loc]))
        elif touch[loc]:
            inst.touch[inst.find(int(gid[loc]))] = True
    return gid


def _place(
    out: np.ndarray, inst: _Instances, lab: np.ndarray, win: _Window, merge_frac: float
) -> None:
    """Merge one window's owned instances into ``out``."""
    stats = _owned(lab, win, out.shape)
    own = stats[0]
    if not own.any():
        return
    view = out[win.wr0 : win.wr1, win.wc0 : win.wc1]
    sel = own[lab]
    gid = _match(inst, lab[sel], view[sel], stats, merge_frac)
    target = inst.roots(gid)[lab]
    cur = inst.roots(view)
    in_core = np.zeros(lab.shape, bool)
    in_core[
        win.r0 - win.wr0 : win.r1 - win.wr0, win.c0 - win.wc0 : win.c1 - win.wc0
    ] = True
    write = sel & ((cur == 0) | (cur == target) | in_core)
    changed = write & (cur != target)
    n = len(inst.parent)
    lost = np.bincount(cur[changed & (cur > 0)], minlength=n)
    for g in np.flatnonzero(lost).tolist():
        inst.area[g] -= int(lost[g])
    gained = np.bincount(target[changed], minlength=n)
    for g in np.flatnonzero(gained).tolist():
        inst.area[g] += int(gained[g])
    view[write] = target[write]
