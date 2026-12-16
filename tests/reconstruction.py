"""Advisory end-to-end benchmark. Run with python -m tests.reconstruction."""

import argparse
import json
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from proper_pixel_art import PixelateConfig, pixelate
from tests.synthetic_mesh import evaluate_mesh, synthetic_cases


def cases():
    """Return the latent pixels, observed image, nominal spacing and actual gaps."""
    for name, family, width, image, _ in synthetic_cases():
        if family == "clean":
            original = np.asarray(image)[::width, ::width]
            yield (
                name,
                Image.fromarray(original).convert("RGBA"),
                image,
                width,
                [width] * 16,
                [width] * 12,
            )

    rng = np.random.default_rng(7)
    palette = np.array(
        [(255, 0, 0, 255), (0, 130, 0, 255), (12, 24, 48, 255), (225, 225, 255, 255)],
        np.uint8,
    )
    base = palette[rng.integers(4, size=(12, 16))]
    for name in (
        "transparent",
        "equal-luma",
        "jpeg",
        "uneven",
        "drift",
        "sparse",
        "small-2",
        "small-3",
        "flat",
    ):
        source = base.copy()
        width = int(name[-1]) if name.startswith("small") else 8
        xs, ys = [width] * 16, [width] * 12
        if name == "transparent":
            source[[0, -1], :] = source[:, [0, -1]] = 0
            source[4:8, 6:10] = 0
            source[2:4, 2:4] = (0, 0, 0, 255)
        elif name == "equal-luma":
            source = palette[np.indices((12, 16)).sum(0) % 2]
        elif name == "uneven":
            xs, ys = [7, 9, 6, 10] * 4, [9, 7] * 6
        elif name == "drift":
            xs, ys = [7] * 5 + [8] * 6 + [9] * 5, [9] * 4 + [8] * 4 + [7] * 4
        elif name == "sparse":
            source[rng.random((12, 16)) > 0.1] = 0
        elif name == "flat":
            source[:] = palette[2]
            # No identifiable period. A single cell is a valid reconstruction.
            source = source[:1, :1]
            xs, ys, width = [128], [16], None
        observed = Image.fromarray(np.repeat(np.repeat(source, ys, axis=0), xs, axis=1))
        if name == "jpeg":
            buffer = BytesIO()
            observed.convert("RGB").save(buffer, format="JPEG", quality=70)
            observed = Image.open(buffer).convert("RGBA")
        yield name, Image.fromarray(source), observed, width, xs, ys


def pixel_metrics(expected, actual):
    """Report color on mutually visible pixels and alpha independently."""
    if actual.size != expected.size:
        return dict(exact_rgb=None, mae=None, alpha=None)
    a, b = (np.asarray(im.convert("RGBA"), dtype=np.int16) for im in (expected, actual))
    visible = (a[..., 3] > 0) & (b[..., 3] > 0)
    delta = np.abs(a[visible, :3] - b[visible, :3])
    return dict(
        exact_rgb=float((delta == 0).all(axis=1).mean()) if delta.size else None,
        mae=float(delta.mean()) if delta.size else None,
        alpha=float((a[..., 3] == b[..., 3]).mean()),
    )


def measure(method):
    cfg = PixelateConfig.from_dict(
        {
            "colors": {
                "method": method,
                "palette": {"num_colors": 256},
                "dominant": {"merge_distance": 0},
            }
        }
    )
    for name, source, image, width, xs, ys in cases():
        result = pixelate(image, config=cfg)
        scale = result.upscale_factor
        expected = [(np.cumsum([0, *gaps]) * scale).tolist() for gaps in (xs, ys)]
        geometry = evaluate_mesh(result.mesh, expected, scale)
        yield dict(
            case=name,
            method=method,
            expected_width=width,
            width=result.pixel_width / scale,
            expected_size=source.size,
            size=result.image.size,
            boundaries=geometry["boundaries_passed"],
            **pixel_metrics(source, result.image),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    rows = [row for method in ("dominant", "palette") for row in measure(method)]
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2) + "\n")
    print(
        "| Case | Method | Width (target / actual) | Size (target / actual) | Boundaries | Exact RGB | MAE | Alpha |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for row in rows:
        values = [
            f"{row[k]:.4f}" if row[k] is not None else "—"
            for k in ("exact_rgb", "mae", "alpha")
        ]
        print(
            f"| {row['case']} | {row['method']} | {row['expected_width'] or '—'} / {row['width']} | "
            f"{row['expected_size']} / {row['size']} | {row['boundaries']} | "
            + " | ".join(values)
            + " |"
        )


if __name__ == "__main__":
    main()
