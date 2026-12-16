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
