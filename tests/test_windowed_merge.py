"""``run_windowed`` gives fbp 0.3.0 labels bit for bit, without the np.unique sorts."""

import builtins

import numpy as np
import pytest

import _ref_v030_windowed as ref
from fbp import FTW_2E, BoundaryVote
from fbp.windowed import _Instances, _owned, _owned_sums_numpy, _Window, run_windowed

METHOD = BoundaryVote(
    foreground="not_background", seed_depth=0.01, min_line_support=0.3, min_area_m2=900
)


def _voronoi(seed: int, shape: tuple[int, int] = (260, 300), n: int = 60) -> tuple:
    """Voronoi fields with boundaries, as (seg, prob) on the 1/255 grid."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[: shape[0], : shape[1]]
    pts = rng.uniform(0, 1, (n, 2)) * shape
    d = np.hypot(y[..., None] - pts[:, 0], x[..., None] - pts[:, 1])
    order = np.sort(d, axis=-1)
    pb = np.clip(np.exp(-((order[..., 1] - order[..., 0]) ** 2) / 4), 0, 1)
    pf = rng.uniform(0.3, 0.95, n)[d.argmin(-1)] * (1 - pb)
    pf[rng.random(n)[d.argmin(-1)] < 0.15] = 0.0
    prob = np.stack([np.clip(1 - pf - pb, 0, 1), pf, pb])
    prob = np.rint(prob * 255).astype(np.float32) / 255
    return prob.argmax(0).astype(np.uint8), prob


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize(("core", "halo"), [(48, 16), (64, 24), (100, 8)])
def test_labels_equal_fbp_0_3_0(seed: int, core: int, halo: int) -> None:
    seg, prob = _voronoi(seed)
    for method in (METHOD, FTW_2E):
        new = run_windowed(method, seg, prob, pixel_area_m2=1.0, core=core, halo=halo)
        old = ref.run_windowed(
            method, seg, prob, pixel_area_m2=1.0, core=core, halo=halo
        )
        assert new.max() > 5
        assert np.array_equal(new, old)


def test_labels_equal_fbp_0_3_0_without_the_fast_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = builtins.__import__

    def no_fast(name, *a, **k):  # noqa: ANN001, ANN002, ANN003, ANN202
        if name == "fbp.core.fast_morph":
            raise ImportError(name)
        return real(name, *a, **k)

    seg, prob = _voronoi(7)
    monkeypatch.setattr(builtins, "__import__", no_fast)
    new = run_windowed(METHOD, seg, prob, pixel_area_m2=1.0, core=64, halo=16)
    monkeypatch.undo()
    old = ref.run_windowed(METHOD, seg, prob, pixel_area_m2=1.0, core=64, halo=16)
    assert np.array_equal(new, old)


def test_owned_sums_kernel_equals_bincount() -> None:
    fm = pytest.importorskip("fbp.core.fast_morph")
    rng = np.random.default_rng(3)
    lab = np.repeat(np.repeat(rng.integers(0, 40, (30, 25)), 7, 0), 9, 1).astype(
        np.int32
    )
    cases: list[tuple[bool, bool, bool, bool]] = [
        (True, False, True, False),
        (False, True, False, True),
        (True, True, True, True),
    ]
    for edges in cases:
        got = fm.owned_sums(lab, 40, edges)
        want = _owned_sums_numpy(lab, 40, edges)
        for g, w in zip(got, want, strict=True):
            np.testing.assert_array_equal(g, w)
    win = _Window(10, 150, 20, 180, 0, 210, 0, 225)
    for g, w in zip(
        _owned(lab, win, (400, 400)),
        ref._owned(lab, ref._Window(*vars(win).values()), (400, 400)),
        strict=True,
    ):
        np.testing.assert_array_equal(g, w)


def test_root_table_matches_find() -> None:
    inst = _Instances()
    rng = np.random.default_rng(0)
    for _ in range(300):
        inst.add(False)
    for a, b in rng.integers(1, 301, (200, 2)).tolist():
        inst.union(a, b)
    table = inst.root_table()
    assert table.tolist() == [inst.find(i) for i in range(len(inst.parent))]
    ids = rng.integers(0, 301, (37, 41)).astype(np.int32)
    assert np.array_equal(inst.roots(ids, rows=5), table[ids])
