import numpy as np
from PIL import Image

from tests.reconstruction import cases, pixel_metrics


def test_pixel_metrics_ignore_invisible_rgb_and_separate_alpha():
    target = Image.new("RGBA", (2, 1), "black")
    actual = Image.new("RGBA", (2, 1))
    actual.putpixel((0, 0), (255, 0, 0, 255))
    assert pixel_metrics(target, actual) == dict(exact_rgb=0, mae=85, alpha=0.5)
    assert pixel_metrics(target, Image.new("RGBA", (2, 1))) == dict(
        exact_rgb=None, mae=None, alpha=0
    )
    assert pixel_metrics(target, Image.new("RGBA", (1, 1))) == dict(
        exact_rgb=None, mae=None, alpha=None
    )


def test_reconstruction_geometry():
    for name, source, observed, _, xs, ys in cases():
        assert source.size == (len(xs), len(ys))
        assert observed.size == (sum(xs), sum(ys))
        if name == "equal-luma":
            assert np.unique(observed.convert("L")).size == 1


def test_equal_luminance_round_trip():
    from proper_pixel_art import PixelateConfig, pixelate

    _, source, observed, width, *_ = next(c for c in cases() if c[0] == "equal-luma")
    for method in ("dominant", "palette"):
        cfg = PixelateConfig.from_dict({"colors": {"method": method}})
        result = pixelate(observed, cfg)
        assert result.pixel_width == width * result.upscale_factor
        np.testing.assert_array_equal(result.image, source)
