"""Main functions for pixelating an image with the pixelate function"""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from proper_pixel_art import colors, mesh, utils
from proper_pixel_art.cells import (
    CellMap,
    CellSampler,
    build_cell_map,
    downsample,
    downsample_binned,
    downsample_quantized,
)
from proper_pixel_art.config import PixelateConfig
from proper_pixel_art.utils import Mesh

# Existing helper imports remain available to Python callers.
__all__ = [
    "pixelate",
    "PixelateResult",
    "CellMap",
    "build_cell_map",
    "downsample",
    "downsample_binned",
    "downsample_quantized",
]


@dataclass
class PixelateResult:
    """Result of :func:`pixelate`.

    Attributes:
        image: The true-resolution RGBA output (after color merging,
            transparency, and result scaling).
        mesh: (lines_x, lines_y) pixel-grid coordinates in the upscaled input
            frame (the input scaled by ``upscale_factor``).
        pixel_width: The input-image pixel width used (detected or configured),
            in upscaled coordinates. For independent axes this reports the
            rounded mean column width. Use mesh for the exact boundaries.
        upscale_factor: The internal upscale factor ``mesh`` and
            ``pixel_width`` refer to; divide by it for original-image
            coordinates.
    """

    image: Image.Image
    mesh: Mesh
    pixel_width: int
    upscale_factor: int


def pixelate(
    image: Image.Image,
    config: PixelateConfig | None = None,
    intermediate_dir: Path | None = None,
    *,
    diagnostics: dict | None = None,
) -> PixelateResult:
    """
    Computes the true resolution pixel art image.

    inputs:
    - image:
        A PIL image to pixelate.
    - config:
        A PixelateConfig bundling every tunable parameter (color method,
        pixel width, scaling, mesh detection, ...). Load one from YAML with
        PixelateConfig.from_yaml; defaults are used when omitted.
    - intermediate_dir:
        directory to save images visualizing intermediate steps.
    - diagnostics:
        Optional dict replaced with the detection method, timings and, when
        attempted, native lattice profiles and scores. Scores are relative
        evidence, not probabilities. No full-resolution images are retained.

    Returns a PixelateResult carrying the pixelated image plus the detected
    mesh and pixel width.
    """
    cfg = config if config is not None else PixelateConfig()

    image_rgba = utils.as_rgba(image)

    if diagnostics is not None:
        start = perf_counter()
    # Calculate the pixel mesh lines
    mesh_lines, upscale_factor, pixel_width = mesh.compute_mesh_with_scaling(
        image_rgba,
        cfg.initial_upscale_factor,
        intermediate_dir=intermediate_dir,
        pixel_width=cfg.pixel_width,
        mesh_config=cfg.mesh,
        diagnostics=diagnostics,
    )

    if diagnostics is not None:
        detected = perf_counter()
    sampler = CellSampler(mesh_lines, image_rgba.size, upscale_factor)
    if cfg.colors.method == "palette":
        processed = colors.palette_img(image_rgba, cfg.colors, intermediate_dir)
        result = sampler.sample(
            np.asarray(processed),
            cfg.colors,
            palette=np.asarray(processed.getpalette(), dtype=np.uint8).reshape(-1, 3),
            alpha=np.asarray(image_rgba.getchannel("A")),
        )
    else:
        result = sampler.sample(np.asarray(image_rgba), cfg.colors)

    if diagnostics is not None:
        sampled = perf_counter()
    if cfg.colors.method == "dominant" and cfg.colors.dominant.merge_distance > 0:
        result = colors.merge_output_colors(
            result,
            cfg.colors.dominant,
            alpha_threshold=cfg.colors.alpha_threshold,
        )

    if cfg.transparent_background:
        result = colors.make_background_transparent(result)

    if cfg.scale_result is not None and cfg.scale_result > 1:
        result = utils.scale_img(result, int(cfg.scale_result))

    if diagnostics is not None:
        diagnostics["seconds"] = {
            "detection": detected - start,
            "sampling": sampled - detected,
            "postprocessing": perf_counter() - sampled,
        }

    return PixelateResult(
        image=result,
        mesh=mesh_lines,
        pixel_width=pixel_width,
        upscale_factor=upscale_factor,
    )
