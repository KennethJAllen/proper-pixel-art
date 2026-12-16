"""Tests for deliberately small 2.0 migration aids."""

import importlib

import pytest


def test_legacy_pixelate_module_reexports_image_api():
    current = importlib.import_module("proper_pixel_art.image")
    with pytest.warns(DeprecationWarning, match="renamed to proper_pixel_art.image"):
        from proper_pixel_art.pixelate import pixelate as old_pixelate

        legacy = importlib.import_module("proper_pixel_art.pixelate")
        assert old_pixelate is current.pixelate
        assert legacy.PixelateResult is current.PixelateResult
        assert legacy.build_cell_map is current.build_cell_map
        assert legacy.downsample is current.downsample

    from proper_pixel_art import pixelate

    assert pixelate is current.pixelate
