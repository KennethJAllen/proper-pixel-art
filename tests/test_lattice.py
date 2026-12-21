"""Geometry and image invariants independent of external benchmark data."""

import numpy as np
import pytest
from PIL import Image

from proper_pixel_art import PixelateConfig, mesh, pixelate
from proper_pixel_art.mesh.lattice import _trace
from tests.reconstruction import cases


def artwork():
    return Image.fromarray(
        np.random.default_rng(39).integers(0, 256, (21, 33, 3), np.uint8)
    )


@pytest.mark.parametrize("size", [(158, 141), (247, 99), (93, 120), (205, 155)])
@pytest.mark.parametrize(
    "resampling", [Image.Resampling.NEAREST, Image.Resampling.BILINEAR]
)
def test_rectangular_fractional_grid(size, resampling):
    source = artwork()
    observed = source.resize(size, resampling)
    diagnostics = {}
    cfg = PixelateConfig.from_dict({"colors": {"dominant": {"merge_distance": 0}}})
    result = pixelate(observed, cfg, diagnostics=diagnostics)
    assert diagnostics["method"] == "lattice"
    assert result.image.size == source.size
    assert result.pixel_width == round(result.upscale_factor * size[0] / source.width)
    for length, count, lines in zip(size, source.size, result.mesh, strict=True):
        assert lines[0] == 0 and lines[-1] == length * result.upscale_factor
        np.testing.assert_allclose(
            np.asarray(lines) / result.upscale_factor,
            np.linspace(0, length, count + 1),
            atol=0.5,
        )
    if resampling == Image.Resampling.NEAREST:
        np.testing.assert_array_equal(result.image.convert("RGB"), source)


@pytest.mark.parametrize("scale", [1, 2, 3])
def test_transpose_and_scale(scale):
    observed = artwork().resize((247, 99), Image.Resampling.NEAREST)
    cfg = PixelateConfig(initial_upscale_factor=scale)
    result = pixelate(observed, cfg)
    other = pixelate(observed.transpose(Image.Transpose.TRANSPOSE), cfg)
    assert other.mesh == result.mesh[::-1]
    np.testing.assert_array_equal(
        np.asarray(result.image).transpose(1, 0, 2), other.image
    )
    assert result.upscale_factor == scale


def test_mixed_luminance_hidden_color_and_debug(tmp_path):
    # Red and green have the same luminance. The transparent hole and blue
    # corner leave some luminance structure but hide most of the grid.
    palette = np.array([[255, 0, 0, 255], [0, 130, 0, 255]], np.uint8)
    source = palette[np.indices((21, 33)).sum(0) % 2]
    source[4:8, 7:12] = 0
    source[0, 0] = [0, 0, 255, 255]
    image = Image.fromarray(source).resize((247, 99), Image.Resampling.NEAREST)
    noisy = np.array(image)
    hidden = noisy[..., 3] == 0
    noisy[hidden, :3] = np.random.default_rng(1).integers(0, 256, (hidden.sum(), 3))
    clean = pixelate(image)
    diagnostics = {"old": True}
    other = pixelate(
        Image.fromarray(noisy), intermediate_dir=tmp_path, diagnostics=diagnostics
    )
    assert clean.mesh == other.mesh
    np.testing.assert_array_equal(other.image, source)
    assert "old" not in diagnostics
    assert len(diagnostics["x"]["edges"]) == image.width
    assert (tmp_path / "mesh.png").is_file()


@pytest.mark.parametrize("name", ["drift", "uneven"])
def test_trace_recovers_actual_cuts(name):
    _, target, image, _, xs, ys = next(c for c in cases() if c[0] == name)
    result = pixelate(image)
    for gaps, axis in zip((xs, ys), result.mesh, strict=True):
        np.testing.assert_array_equal(
            axis, np.cumsum([0, *gaps]) * result.upscale_factor
        )
    np.testing.assert_array_equal(result.image, target)


def test_trace_skips_a_spurious_peak_and_fills_an_occlusion():
    cuts = _trace(np.array([10, 20, 22, 40, 50]), np.array([1, 1, 0.1, 1, 1]), 60, 10)
    np.testing.assert_array_equal(cuts, np.arange(0, 61, 10))


@pytest.mark.parametrize(
    "config",
    [
        {"pixel_width": 5},
        {"mesh": {"snap_lines": False}},
        {"mesh": {"validate_width": False}},
    ],
)
def test_legacy_controls_skip_lattice(config, monkeypatch):
    def unexpected(*args):
        pytest.fail("Lattice inference must respect explicit mesh settings")

    monkeypatch.setattr(mesh, "lattice_mesh", unexpected)
    result = pixelate(artwork().resize((158, 141)), PixelateConfig.from_dict(config))
    if "pixel_width" in config:
        assert result.pixel_width == 5 * result.upscale_factor


def test_random_shapes_are_covered_and_deterministic():
    rng = np.random.default_rng(56)
    for w, h in [(12, 13), (24, 17), (41, 14), (41, 40), (1, 1), (2, 80), (128, 129)]:
        image = Image.fromarray(rng.integers(0, 256, (h, w, 4), np.uint8))
        result = pixelate(image)
        assert result.mesh == pixelate(image).mesh
        for n, lines in zip(image.size, result.mesh, strict=True):
            assert lines[0] == 0 and lines[-1] == n * result.upscale_factor
            assert np.all(np.diff(lines) > 0)


@pytest.mark.parametrize(
    "name,expected", [("bat", (28, 28)), ("blob", (30, 29)), ("ash", (52, 60))]
)
def test_conflicting_periods_preserve_local_anchors(name, expected):
    """A harmonic or opposite phase used to stretch or damage these subjects."""
    from tests.cases import PIXELATE_PNG_CASES

    with Image.open(PIXELATE_PNG_CASES[name]["path"]) as image:
        lines, _, _ = mesh.compute_mesh_with_scaling(image)
    assert tuple(len(axis) - 1 for axis in lines) == expected
