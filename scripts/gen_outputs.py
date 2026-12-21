#!/usr/bin/env python3
"""Regenerate pixelation outputs for visual quality validation.

    uv run python scripts/gen_outputs.py

Pixelates every case in ``tests/cases.py`` into the gitignored
``tests/outputs/{name}/`` for eyeballing algorithm changes. See
CONTRIBUTING.md -> Visual validation.
"""

import argparse
import shutil
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

# Make the repo root importable so ``tests.cases`` resolves when run as a script.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from proper_pixel_art import PixelateConfig, PixelateResult, pixelate, utils  # noqa: E402
from tests.cases import PIXELATE_PNG_CASES  # noqa: E402

OUTPUT_DIR = ROOT / "tests" / "outputs"


def release_files():
    """Map stable GitHub asset names to the outputs used in the README and gallery."""
    for case in PIXELATE_PNG_CASES:
        for step in ("result", "mesh"):
            yield f"{case}-{step}.png", Path(case) / f"{step}.png"
    for step in ("edges", "closed_edges", "lines"):
        yield f"blob-{step}.png", Path("blob") / f"{step}.png"


def stage_release(rendered: Path, destination: Path) -> None:
    """Stage only verified PNGs in a fresh directory, never stale debug files."""
    if destination.resolve().is_relative_to((ROOT / "assets").resolve()):
        raise ValueError("The reference assets are frozen")
    destination.mkdir(parents=True, exist_ok=False)
    for name, relative in release_files():
        source = rendered / relative
        with Image.open(source, formats=["PNG"]) as image:
            image.verify()
        shutil.copyfile(source, destination / name)


def mesh_preview(source: Image.Image, result: PixelateResult) -> Image.Image:
    """Draw at preview size so downscaling cannot erase one-pixel lines."""
    preview = ImageOps.contain(
        source.convert("RGBA"), (384, 384), Image.Resampling.NEAREST
    )
    xs, ys = result.mesh
    scale = result.upscale_factor
    lines = (
        [round(x * preview.width / (scale * source.width)) for x in xs],
        [round(y * preview.height / (scale * source.height)) for y in ys],
    )
    return utils.overlay_mesh_lines(preview, lines)


def comparison(images):
    sheet = Image.new("RGB", (4 * 384, 416), "#eeeeee")
    draw = ImageDraw.Draw(sheet)
    for index, (label, image) in enumerate(images):
        left = index * 384
        draw.text((left + 8, 8), label, fill="black")
        if image is not None:
            preview = ImageOps.contain(
                image.convert("RGBA"), (384, 384), Image.Resampling.NEAREST
            )
            sheet.paste(
                preview,
                (left + (384 - preview.width) // 2, 32 + (384 - preview.height) // 2),
                preview,
            )
    return sheet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        default=ROOT / "assets",
        help="Earlier output directory containing <name>/result.png",
    )
    parser.add_argument(
        "--release-dir",
        type=Path,
        help="Also stage release assets in this new directory",
    )
    args = parser.parse_args()
    if args.output_dir.resolve().is_relative_to((ROOT / "assets").resolve()):
        parser.error("The reference assets are frozen")
    if args.output_dir.resolve() == args.baseline_dir.resolve():
        parser.error("Choose separate baseline and output directories")
    for name, params in PIXELATE_PNG_CASES.items():
        out_dir = args.output_dir / name
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"Regenerating {name}...")
        img = Image.open(params["path"])
        result = pixelate(
            img,
            config=PixelateConfig.from_dict(params["config"]),
            intermediate_dir=out_dir,
        )
        result.image.save(out_dir / "result.png")
        baseline = args.baseline_dir / name / "result.png"
        previous = Image.open(baseline) if baseline.exists() else None
        comparison(
            [
                ("Input", img),
                ("Previous" if previous else "No baseline", previous),
                ("Current", result.image),
                ("Mesh", mesh_preview(img, result)),
            ]
        ).save(out_dir / "comparison.png")
        print(
            f"  wrote {out_dir / 'result.png'} ({result.image.width}x{result.image.height})"
        )

    if args.release_dir:
        stage_release(args.output_dir, args.release_dir)

    print(
        f"\nRegenerated {len(PIXELATE_PNG_CASES)} case(s) in "
        f"{args.output_dir}/. "
        "Review comparison.png in each directory."
    )


if __name__ == "__main__":
    main()
