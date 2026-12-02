"""Watershed regions, connected components, and the label bookkeeping they share."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label as ndi_label
from skimage.morphology import h_maxima, h_minima, local_maxima, local_minima
from skimage.segmentation import watershed


@dataclass(frozen=True)
class Regions:
    """One watershed's output plus the marker bookkeeping around it."""

    labels: np.ndarray  # int32, 0 outside fg and on lines (when lines=True)
    lines: np.ndarray  # bool, watershed lines inside fg
    markers: np.ndarray  # int32 marker image
    n_markers: int
    fallback: bool  # True when no marker was found and labels = components(fg)


def components(fg: np.ndarray) -> np.ndarray:
    """Connected components of the foreground."""
    out, _ = ndi_label(fg)
    return out.astype(np.int32, copy=False)


def label_counts(lab: np.ndarray, n: int = 0) -> np.ndarray:
    """Pixel count per label (``np.bincount``), in row blocks.

    ``np.bincount`` first copies its input to int64, twice the size of an int32 label
    image, so count block by block instead (integer sums, the same result).
    """
    flat = lab.reshape(-1, lab.shape[-1]) if lab.ndim > 1 else lab.reshape(1, -1)
    out = np.zeros(max(n, int(lab.max(initial=0)) + 1), np.int64)
    for r0 in range(0, flat.shape[0], 512):
        out += np.bincount(flat[r0 : r0 + 512].ravel(), minlength=len(out))
    return out


def relabel_dense(lab: np.ndarray) -> np.ndarray:
    """Labels remapped to a dense 0..n range, preserving background."""
    if lab.size == 0 or int(lab.min()) < 0:
        _, dense = np.unique(lab, return_inverse=True)
        dense = dense.reshape(lab.shape).astype(np.int32, copy=False)
        if lab.size and lab.min() != 0:
            dense += 1
        return dense
    # same as the rank in np.unique(lab), without sorting the image
    present = np.zeros(int(lab.max()) + 1, bool)
    present[lab] = True
    lut = (np.cumsum(present) - 1).astype(np.int32)
    if not present[0]:
        lut += 1
    return lut[lab]


def lines_from_labels(lab: np.ndarray, fg: np.ndarray) -> np.ndarray:
    """1-px lines between different labels so adjacent regions never touch."""
    p = np.pad(lab, 1)
    c = p[1:-1, 1:-1]
    diff = ((p[:-2, 1:-1] != c) & (p[:-2, 1:-1] > 0)) | (
        (p[1:-1, :-2] != c) & (p[1:-1, :-2] > 0)
    )
    out = lab.copy()
    out[diff & fg & (c > 0)] = 0
    return out


def neighbours4(padded: np.ndarray, r: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Values at the 4-neighbourhood of ``(r, c)`` in a 1-padded image."""
    return np.stack(
        [
            padded[r, c + 1],
            padded[r + 2, c + 1],
            padded[r + 1, c],
            padded[r + 1, c + 2],
        ],
        axis=1,
    )


def pairs_at_lines(
    inst: np.ndarray, lines: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per line pixel: (rows, cols, (n_px, 2) sorted label pairs).

    The pair is the two largest distinct positive neighbour labels; pixels
    touching < 2 labels get (0, 0).
    """
    p = np.pad(inst, 1)
    r, c = np.nonzero(lines)
    nb = neighbours4(p, r, c)
    nb.sort(axis=1)
    first = nb[:, :1]
    distinct = np.concatenate(
        [first, np.where(nb[:, 1:] != nb[:, :-1], nb[:, 1:], 0)], axis=1
    )
    distinct.sort(axis=1)
    top2 = distinct[:, -2:]  # two largest distinct (0 if fewer than two)
    top2[top2[:, 0] == 0] = 0
    return r, c, top2


def _morphology(backend: str) -> tuple:
    """The h-maxima and watershed functions for ``backend``."""
    if backend == "skimage":
        return h_maxima, watershed
    if backend == "fast":
        from fbp.core.fast_morph import h_maxima_itk, watershed_bucket  # noqa: PLC0415  (optional [fast] extra)

        return h_maxima_itk, watershed_bucket
    raise ValueError(backend)


def watershed_regions(  # noqa: PLR0913  (keyword-only flags)
    surface: np.ndarray,
    fg: np.ndarray,
    h: float,
    *,
    lines: bool = True,
    mode: str = "max",
    backend: str = "skimage",
) -> Regions:
    """Watershed inside ``fg``, seeded at ``surface``'s own extrema.

    ``backend="fast"`` runs the h-maxima and the watershed on integer levels
    (``fbp.core.fast_morph``). It applies to ``mode="max"`` only and needs the
    surface on the 1/255 grid.

    ``mode="max"`` (every other caller) seeds on maxima: ``h > 0`` seeds
    ``h``-maxima at least ``h`` deep, ``h == 0`` seeds every regional maximum,
    and outside ``fg`` is masked to 0 for the seed search (harmless for the
    non-negative distance/probability surfaces every ``max`` caller uses,
    since 0 is already their own floor).

    ``mode="min"`` (owt only) seeds on minima instead, matching
    ``skimage.morphology.h_minima``/``local_minima`` directly. It masks
    outside ``fg`` by *substituting* ``surface.max() + 1`` there rather than
    multiplying by ``fg``: h_maxima/h_minima's floating-point tolerance scales
    with each pixel's own magnitude, so zeroing every masked-out pixel would
    change the in-``fg`` pixels' tolerance too when negated into a maxima
    search, and does occasionally flip which of two nearly-tied real pixels
    counts as the seed on real patches (see the owt port report).

    Falls back to plain connected components of ``fg`` when no marker
    survives.
    """
    z = np.zeros(fg.shape, dtype=np.int32)
    if not fg.any():
        return Regions(z, np.zeros(fg.shape, dtype=bool), z, 0, True)
    if mode == "max" and backend == "fast" and h > 0:
        return _watershed_regions_levels(surface, fg, h, lines)
    if mode == "max":
        hmax, ws = _morphology(backend)
        seed = surface * fg
        peaks = (hmax(seed, h=h) & fg) if h > 0 else (local_maxima(seed) & fg)
        flood_surface = -surface
    elif mode == "min":
        ws = watershed
        seed = np.where(fg, surface, surface.max() + 1.0).astype(surface.dtype)
        peaks = (h_minima(seed, h=h) & fg) if h > 0 else (local_minima(seed) & fg)
        flood_surface = surface
    else:
        raise ValueError(mode)
    markers, n = ndi_label(peaks)
    markers = markers.astype(np.int32, copy=False)
    if n == 0:
        return Regions(components(fg), np.zeros(fg.shape, dtype=bool), markers, 0, True)
    labels = ws(flood_surface, markers=markers, mask=fg, watershed_line=lines)
    labels = labels.astype(np.int32, copy=False)
    line_mask = (fg & (labels == 0)) if lines else np.zeros(fg.shape, dtype=bool)
    return Regions(labels, line_mask, markers, int(n), False)


def _watershed_regions_levels(
    surface: np.ndarray, fg: np.ndarray, h: float, lines: bool
) -> Regions:
    """``watershed_regions(mode="max", backend="fast")`` on uint8 levels.

    Same result as the float path, which builds ``surface * fg`` and ``-surface`` as
    full float copies only to turn each back into levels; here each is converted in row
    blocks straight from ``surface``.
    """
    from fbp.core.fast_morph import (  # noqa: PLC0415  (optional [fast] extra)
        _to_levels,
        h_levels,
        h_maxima_levels,
        watershed_levels,
    )

    seed = _to_levels(surface, "h_maxima input", mask=fg)
    peaks = h_maxima_levels(seed, h_levels(h)).view(bool)
    del seed
    peaks &= fg
    markers, n = ndi_label(peaks)
    del peaks
    markers = markers.astype(np.int32, copy=False)
    if n == 0:
        z = np.zeros(fg.shape, dtype=bool)
        return Regions(components(fg), z, markers, 0, True)
    cost = _to_levels(surface, "watershed input", 1.0, negate=True)
    labels = watershed_levels(cost, markers, fg)
    del cost
    line_mask = (fg & (labels == 0)) if lines else np.zeros(fg.shape, dtype=bool)
    return Regions(labels, line_mask, markers, int(n), False)
