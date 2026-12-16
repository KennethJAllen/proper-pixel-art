#!/usr/bin/env python3
"""Regenerate pixelation outputs for visual quality validation.

    uv run python scripts/gen_outputs.py

Pixelates every case in ``tests/cases.py`` into the gitignored
``tests/outputs/{name}/`` for eyeballing algorithm changes. See
CONTRIBUTING.md -> Visual validation.
"""

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

# Make the repo root importable so ``tests.cases`` resolves when run as a script.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from proper_pixel_art import PixelateConfig, pixelate  # noqa: E402
from tests.cases import PIXELATE_PNG_CASES  # noqa: E402

OUTPUT_DIR = ROOT / "tests" / "outputs"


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
        ).image
        result.save(out_dir / "result.png")
        baseline = args.baseline_dir / name / "result.png"
        previous = Image.open(baseline) if baseline.exists() else None
        comparison(
            [
                ("Input", img),
                ("Previous" if previous else "No baseline", previous),
                ("Current", result),
                ("Mesh", Image.open(out_dir / "mesh.png")),
            ]
        ).save(out_dir / "comparison.png")
        print(f"  wrote {out_dir / 'result.png'} ({result.width}x{result.height})")

    print(
        f"\nRegenerated {len(PIXELATE_PNG_CASES)} case(s) in "
        f"{args.output_dir}/. "
        "Compare them by eye against the committed examples in assets/."
    )


if __name__ == "__main__":
    main()
