"""The lean-memory fast backend gives the same labels as fbp 0.2.1, bit for bit."""

import numpy as np
import pytest

pytest.importorskip("SimpleITK")
pytest.importorskip("numba")

from scipy.ndimage import label as ndi_label

import _ref_v021 as ref
import fbp.core.fast_morph as fm
import fbp.core.postprocess as pp
import fbp.core.regions as rg
import fbp.methods.boundaryvote as bvm
from fbp import FTW_2E, BoundaryVote
from fbp.methods import base


def _prob(seed: int, shape: tuple[int, int] = (200, 240)) -> np.ndarray:
    """A uint8-style (background, field, boundary) prediction of Voronoi fields."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[: shape[0], : shape[1]]
    pts = rng.uniform(0, 1, (24, 2)) * shape
    d = np.hypot(y[..., None] - pts[:, 0], x[..., None] - pts[:, 1])
    order = np.sort(d, axis=-1)
    edge = order[..., 1] - order[..., 0]  # distance to the nearest field border
    pb = np.exp(-(edge**2) / 4) + rng.normal(0, 0.08, shape)
    field = rng.uniform(0.3, 0.95, 24)[d.argmin(-1)]  # some fields are weak
    field[rng.random(24)[d.argmin(-1)] < 0.15] = 0.08  # a few non-fields
    pf = field * (1 - pb) + rng.normal(0, 0.08, shape)
    pb, pf = np.clip(pb, 0, 1), np.clip(pf, 0, 1)
    pf = np.minimum(pf, 1 - pb)
    pbg = np.clip(1 - pf - pb, 0, 1)
    u8 = np.rint(np.stack([pbg, pf, pb]) * 255).astype(np.uint8)
    return (u8.astype(np.float32) / 255).astype(np.float16)  # what bv_window passes


def _labels(seed: int, shape: tuple[int, int] = (120, 140)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lab = np.kron(rng.integers(0, 40, (shape[0] // 4, shape[1] // 4)), np.ones((4, 4)))
    lab[rng.random(lab.shape) < 0.1] = 0
    return lab.astype(np.int32) * 7  # sparse label ids


def _ref_regions_levels(surface, fg, h, lines):  # noqa: ANN001, ANN202
    """0.2.1's float fast path, with 0.2.1's h-maxima and flood."""
    seed = surface * fg
    peaks = ref.h_maxima_itk(seed, h=h) & fg
    markers, n = ndi_label(peaks)
    markers = markers.astype(np.int32, copy=False)
    if n == 0:
        z = np.zeros(fg.shape, dtype=bool)
        return rg.Regions(rg.components(fg), z, markers, 0, True)
    labels = ref.watershed_bucket(-surface, markers=markers, mask=fg)
    labels = labels.astype(np.int32, copy=False)
    line_mask = (fg & (labels == 0)) if lines else np.zeros(fg.shape, dtype=bool)
    return rg.Regions(labels, line_mask, markers, int(n), False)


@pytest.fixture
def v021(monkeypatch: pytest.MonkeyPatch) -> None:
    """Swap every changed function back to its 0.2.1 version."""
    monkeypatch.setattr(rg, "_watershed_regions_levels", _ref_regions_levels)
    monkeypatch.setattr(fm, "quantize_prob", ref.quantize_prob)
    monkeypatch.setattr(base, "relabel_dense", ref.relabel_dense)
    monkeypatch.setattr(base, "drop_low_field", ref.drop_low_field)
    monkeypatch.setattr(
        base, "label_counts", lambda a, n=0: np.bincount(a.ravel(), minlength=n)
    )
    monkeypatch.setattr(pp, "drop_small", ref.drop_small)
    monkeypatch.setattr(bvm, "merge_by_lines", ref.merge_by_lines)


@pytest.mark.parametrize("seed", range(6))
def test_watershed_matches_v021_kernel(seed: int) -> None:
    prob = fm.quantize_prob(_prob(seed))
    surf = (1 - prob[2]).astype(np.float32)
    fg = prob[1] + prob[2] > prob[0]
    seed_img = surf * fg
    markers, n = ndi_label(ref.h_maxima_itk(seed_img, h=0.01) & fg)
    assert n > 0
    got = fm.watershed_bucket(-surf, markers=markers, mask=fg)
    want = ref.watershed_bucket(-surf, markers=markers, mask=fg)
    assert np.array_equal(got, want)
    assert np.array_equal(
        fm.h_maxima_itk(seed_img, h=0.01), ref.h_maxima_itk(seed_img, h=0.01)
    )


@pytest.mark.parametrize("seed", range(4))
def test_bookkeeping_matches_v021(seed: int) -> None:
    lab = _labels(seed)
    assert np.array_equal(rg.relabel_dense(lab), ref.relabel_dense(lab))
    assert np.array_equal(rg.relabel_dense(lab + 1), ref.relabel_dense(lab + 1))
    for a in (1, 16, 40):
        assert np.array_equal(pp.drop_small(lab, a), ref.drop_small(lab, a))
    pf = fm.quantize_prob(_prob(seed, lab.shape))[1]
    for m in (0.1, 0.25, 0.5):
        assert np.array_equal(
            pp.drop_low_field(lab, pf, m), ref.drop_low_field(lab, pf, m)
        )
    np.testing.assert_array_equal(rg.label_counts(lab), np.bincount(lab.ravel()))


def test_quantize_and_levels_match_v021() -> None:
    p = _prob(0)
    assert np.array_equal(fm.quantize_prob(p), ref.quantize_prob(p))
    q = fm.quantize_prob(p)
    assert np.array_equal(fm._to_levels(q[2], "x"), ref._to_levels(q[2], "x"))
    assert np.array_equal(
        fm._to_levels(q[2], "x", 1.0, negate=True), ref._to_levels(-q[2] + 1.0, "x")
    )


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize(
    "method", [FTW_2E, BoundaryVote(seed_depth=0.05, min_line_support=0.3, fast=True)]
)
def test_end_to_end_matches_v021(
    seed: int, method: BoundaryVote, request: pytest.FixtureRequest
) -> None:
    prob = _prob(seed)
    seg = prob.argmax(0).astype(np.uint8)
    got = method(seg, prob, pixel_area_m2=6.25)
    request.getfixturevalue("v021")
    want = method(seg, prob, pixel_area_m2=6.25)
    assert want.max() > 3  # the synthetic scene has several parcels
    assert np.array_equal(got, want)


@pytest.mark.parametrize("seed", range(4))
def test_uint8_levels_match_float_input(seed: int) -> None:
    p16 = _prob(seed)
    lv = np.rint(p16.astype(np.float32) * 255).astype(np.uint8)
    assert np.array_equal(pp.levels_to_prob(lv), fm.quantize_prob(p16))
    seg = lv.argmax(0).astype(np.uint8)
    assert np.array_equal(seg, p16.argmax(0))
    got = FTW_2E(seg, lv, pixel_area_m2=6.25)
    assert got.max() > 3
    assert np.array_equal(got, FTW_2E(seg, p16, pixel_area_m2=6.25))


def test_uint8_levels_without_fast_backend() -> None:
    p16 = _prob(1)
    lv = np.rint(p16.astype(np.float32) * 255).astype(np.uint8)
    seg = lv.argmax(0).astype(np.uint8)
    slow = BoundaryVote(seed_depth=0.05, min_line_support=0.3)
    want = slow(seg, pp.levels_to_prob(lv), pixel_area_m2=6.25)
    assert np.array_equal(slow(seg, lv, pixel_area_m2=6.25), want)
