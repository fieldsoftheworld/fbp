import numpy as np
import pytest

pytest.importorskip("numba")

from fbp.core.zonal import Stat, label_stats, pack_layers

RNG = np.random.default_rng(7)


def _scene(h: int = 200, w: int = 260, n: int = 40) -> tuple:
    yy, xx = np.mgrid[0:h, 0:w]
    lab = ((yy // 23) * 13 + xx // 21).astype(np.int32) % n
    lab[RNG.random((h, w)) < 0.05] = 0
    u8 = RNG.integers(0, 256, (2, h, w)).astype(np.uint8)
    slope = (RNG.random((h // 12 + 3, w // 12 + 3)) * 60).astype(np.float32)
    slope[2:4, 3:6] = np.nan
    slope[5, 5] = np.inf
    water = RNG.random(slope.shape) > 0.8
    nod = RNG.integers(0, 4, (h // 16 + 2, w // 16 + 2)).astype(np.uint8)
    return lab, n, u8, slope, water, nod


def _bincount(lab: np.ndarray, n: int, w: np.ndarray) -> np.ndarray:
    m = lab > 0
    return np.bincount(lab[m], weights=np.asarray(w, np.float64)[m], minlength=n)


def _coarse(a: np.ndarray, f: int, r0: int, c0: int, shape: tuple) -> np.ndarray:
    rr = np.minimum((r0 + np.arange(shape[0])) // f, a.shape[0] - 1)
    cc = np.minimum((c0 + np.arange(shape[1])) // f, a.shape[1] - 1)
    return a[np.ix_(rr, cc)]


@pytest.mark.parametrize("offset", [(0, 0), (37, 11)])
def test_matches_bincount_bit_for_bit(offset: tuple[int, int]) -> None:
    lab, n, u8, slope, water, nod = _scene()
    r0, c0 = offset
    layers = ((slope, 12), (water.astype(np.float32), 12), (nod.astype(np.float32), 16))
    stats = (
        Stat(0),
        Stat(0, "gt", 30),
        Stat(0, nan_to_num=True),
        Stat(1),
        Stat(2, "ge", 1),
        Stat(2, "ge", 3),
    )
    cnt, sums = label_stats(
        lab, n, fine=u8, fine_div=255.0, layers=layers, stats=stats, offset=offset
    )
    yy, xx = np.mgrid[0 : lab.shape[0], 0 : lab.shape[1]]
    s = _coarse(slope, 12, r0, c0, lab.shape)
    q = _coarse(nod, 16, r0, c0, lab.shape)
    expect = [
        _bincount(lab, n, yy),
        _bincount(lab, n, xx),
        _bincount(lab, n, u8[0] / 255.0),
        _bincount(lab, n, u8[1] / 255.0),
        _bincount(lab, n, s),
        _bincount(lab, n, s > 30),
        _bincount(lab, n, np.nan_to_num(s)),
        _bincount(lab, n, _coarse(water, 12, r0, c0, lab.shape)),
        _bincount(lab, n, q >= 1),
        _bincount(lab, n, q >= 3),
    ]
    assert np.array_equal(cnt, np.bincount(lab[lab > 0], minlength=n))
    assert cnt[0] == 0
    assert np.array_equal(sums, np.vstack(expect), equal_nan=True)


def test_strided_labels_and_packed_layers_agree() -> None:
    lab, n, _, slope, _, _ = _scene()
    packed = pack_layers(((slope, 12),))
    a = label_stats(lab[:, 10:200], n, layers=packed, stats=(Stat(0),), offset=(0, 10))
    b = label_stats(
        lab[:, 10:200].copy(),
        n,
        layers=((slope, 12),),
        stats=(Stat(0),),
        offset=(0, 10),
    )
    assert all(np.array_equal(x, y, equal_nan=True) for x, y in zip(a, b, strict=True))


def test_no_fine_no_layers_gives_count_and_centroid_sums() -> None:
    lab = np.array([[0, 1, 1], [2, 2, 1]], np.int32)
    cnt, sums = label_stats(lab, 3)
    assert cnt.tolist() == [0, 3, 2]
    assert sums.shape == (2, 3)
    assert sums[:, 1].tolist() == [1.0, 5.0]  # rows 0+0+1, cols 1+2+2


def test_label_out_of_range_raises() -> None:
    with pytest.raises(ValueError, match="not < n"):
        label_stats(np.array([[0, 5]], np.int32), 3)


def test_stat_without_layer_raises() -> None:
    with pytest.raises(ValueError, match="layer"):
        label_stats(np.zeros((2, 2), np.int32), 1, stats=(Stat(0),))


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_warmup_runs(dtype: type) -> None:
    pytest.importorskip("SimpleITK")
    from fbp import warmup  # noqa: PLC0415

    warmup(dtype)
