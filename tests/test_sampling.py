"""Check native sampling against explicitly repeated pixels."""

import numpy as np
import pytest
import reference_colors

from proper_pixel_art import cells
from proper_pixel_art.config import ColorConfig, DominantConfig


def _fixture(scale):
    rng = np.random.default_rng(453)
    rgba = rng.integers(0, 256, size=(14, 19, 4), dtype=np.uint8)
    rgba[:3, :, 3] = 0
    # Partial coverage and subpixel cuts in both directions. Include cells
    # with fewer than four samples, even at the largest scale.
    mesh = (
        [1, 2, 5, 11, 13 * scale, 19 * scale],
        [0, 1, 4, 7, 10 * scale, 14 * scale - 1],
    )
    return rgba, mesh


def _cell_slices(mesh):
    xs, ys = mesh
    for row, (top, bottom) in enumerate(zip(ys, ys[1:], strict=False)):
        for col, (left, right) in enumerate(zip(xs, xs[1:], strict=False)):
            yield row, col, np.s_[top:bottom, left:right]


@pytest.mark.parametrize("scale", [1, 2, 3, 5])
@pytest.mark.parametrize("bin_size", [8, 52, 256])
def test_native_dominant_matches_scalar_expansion(scale, bin_size, monkeypatch):
    monkeypatch.setattr(cells, "_BATCH_SAMPLES", 40)
    rgba, mesh = _fixture(scale)
    config = ColorConfig(
        alpha_threshold=100,
        transparency_majority_fraction=0.75,
        dominant=DominantConfig(bin_size=bin_size),
    )
    sampler = cells.CellSampler(mesh, (19, 14), scale)
    actual = np.asarray(sampler.sample(rgba, config))
    repeated = rgba.repeat(scale, 0).repeat(scale, 1)
    for row, col, region in _cell_slices(mesh):
        expected = reference_colors.get_cell_color_skip_quantization(
            repeated[region],
            alpha_threshold=100,
            majority_fraction=0.75,
            bin_size=bin_size,
        )
        np.testing.assert_array_equal(actual[row, col], expected)


@pytest.mark.parametrize("scale", [1, 2, 3, 5])
def test_native_palette_votes_match_expansion(scale, monkeypatch):
    monkeypatch.setattr(cells, "_BATCH_SAMPLES", 60)
    rgba, mesh = _fixture(scale)
    palette = np.array([[200, 0, 255], [1, 2, 3], [0, 0, 0]], dtype=np.uint8)
    indices = rgba[..., 0] % len(palette)
    alpha = rgba[..., 3]
    sampler = cells.CellSampler(mesh, (19, 14), scale)
    actual = np.asarray(
        sampler.sample(
            indices, ColorConfig(method="palette"), palette=palette, alpha=alpha
        )
    )
    repeated = indices.repeat(scale, 0).repeat(scale, 1)
    visible = alpha.repeat(scale, 0).repeat(scale, 1) >= 128
    for row, col, region in _cell_slices(mesh):
        votes = repeated[region][visible[region]]
        if len(votes) * 2 <= repeated[region].size:
            expected = (0, 0, 0, 0)
        else:
            expected = (*palette[np.bincount(votes).argmax()], 255)
        np.testing.assert_array_equal(actual[row, col], expected)


def test_sparse_bins_ties_and_scaled_pixel_count():
    # Two source samples become eight scaled pixels. Binning now applies
    # and tied bins must choose the lower index instead of averaging the pair.
    rgba = np.array([[[255, 255, 255, 255], [0, 0, 0, 255]]], np.uint8)
    sampler = cells.CellSampler(([0, 4], [0, 2]), (2, 1), 2)
    config = ColorConfig(dominant=DominantConfig(bin_size=1))
    assert sampler.sample(rgba, config).getpixel((0, 0)) == (0, 0, 0, 255)
