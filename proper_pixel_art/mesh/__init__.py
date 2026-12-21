"""Coordinate mesh detection and expose the existing mesh helper API."""

import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

from proper_pixel_art import utils
from proper_pixel_art.config import MeshConfig
from proper_pixel_art.utils import Mesh

from .construction import homogenize_lines, snap_anchor_lines
from .detection import (
    _detection_crop,
    close_edges,
    cluster_lines,
    compute_gradient_profiles,
    compute_grey,
    detect_mesh_lines,
    edges_from_grey,
)
from .estimation import (
    estimate_axis_width,
    estimate_width_by_autocorrelation,
    estimate_width_from_profile,
    get_pixel_width,
    regular_mesh,
    resolve_pixel_width,
)
from .lattice import lattice_mesh
from .scoring import score_mesh, select_pixel_width

__all__ = [
    "compute_mesh",
    "compute_mesh_from_edges",
    "compute_mesh_with_scaling",
    "is_trivial_mesh",
    "with_scale_fallback",
    "compute_gradient_profiles",
    "compute_grey",
    "detect_mesh_lines",
    "edges_from_grey",
    "close_edges",
    "cluster_lines",
    "homogenize_lines",
    "snap_anchor_lines",
    "estimate_axis_width",
    "estimate_width_by_autocorrelation",
    "estimate_width_from_profile",
    "get_pixel_width",
    "resolve_pixel_width",
    "score_mesh",
    "select_pixel_width",
]

logger = logging.getLogger(__name__)


def compute_mesh_from_edges(
    closed_edges: np.ndarray,
    pixel_width: int | None = None,
    intermediate_dir: Path | None = None,
    original_img: Image.Image | None = None,
    mesh_config: MeshConfig | None = None,
    profiles: tuple[np.ndarray, np.ndarray] | None = None,
    score_image: np.ndarray | None = None,
) -> tuple[Mesh, int]:
    """
    Compute mesh from a closed edge map using Hough transform and line homogenization.

    Args:
        closed_edges: Binary edge map (uint8, values 0 or 255)
        pixel_width: If set, skips automatic pixel width detection
        intermediate_dir: If set, saves debug images (requires original_img)
        original_img: Original image for debug visualization overlays
        mesh_config: Tunable mesh-detection parameters (Hough, clustering, ...)
        profiles: Optional (profile_x, profile_y) 1-D projection profiles in
            edge-map coordinates. Used to snap interpolated lines to gradient
            evidence and as a pixel-width fallback when Hough finds few lines.
        score_image: Optional grayscale array in edge-map coordinates. When
            given (and ``mesh_config.validate_width``), candidate pixel widths
            are validated by reconstruction error instead of trusted blindly.

    Returns:
        Tuple of (pixel mesh (mesh_x, mesh_y), pixel width used) — the width is
        the configured one when given, otherwise the detected one, in edge-map
        coordinates.
    """
    mesh_config = mesh_config or MeshConfig()
    if intermediate_dir is not None:
        intermediate_dir.mkdir(parents=True, exist_ok=True)
    mesh_initial = detect_mesh_lines(closed_edges, mesh_config)

    # Align anchors with gradient evidence before estimating the width from
    # their gaps and before homogenizing between them.
    if profiles is not None and mesh_config.snap_lines:
        mesh_initial = (
            snap_anchor_lines(mesh_initial[0], profiles[0], mesh_config),
            snap_anchor_lines(mesh_initial[1], profiles[1], mesh_config),
        )

    lines_x, lines_y = mesh_initial
    profile_x, profile_y = profiles if profiles is not None else (None, None)

    if pixel_width is None:
        # Compute each profile's peak/autocorrelation width estimate once and
        # reuse them for both the per-axis fallback and the candidate list.
        if profiles is not None:
            auto_x = estimate_width_by_autocorrelation(profile_x)
            auto_y = estimate_width_by_autocorrelation(profile_y)
            # Missing or extra peaks can bias the gap median toward harmonics.
            peak_x = estimate_width_from_profile(profile_x) if auto_x is None else None
            peak_y = estimate_width_from_profile(profile_y) if auto_y is None else None
        else:
            peak_x = peak_y = auto_x = auto_y = None
        width_x = estimate_axis_width(lines_x, peak_x, auto_x, mesh_config)
        width_y = estimate_axis_width(lines_y, peak_y, auto_y, mesh_config)
        pixel_width = resolve_pixel_width(width_x, width_y, mesh_config)
        if pixel_width is None:
            # Pool sparse interior gaps. With no evidence use one cell.
            interior = [lines_x[1:-1], lines_y[1:-1]]
            pixel_width = (
                get_pixel_width(interior, mesh_config.trim_outlier_fraction)
                if any(len(axis) >= 2 for axis in interior)
                else max(closed_edges.shape)
            )
        if mesh_config.validate_width and score_image is not None and pixel_width >= 2:
            candidates = [
                w
                for w in (pixel_width, width_x, width_y, peak_x, peak_y, auto_x, auto_y)
                if w is not None
            ]
            estimated_width = pixel_width
            pixel_width, width_scores = select_pixel_width(
                score_image,
                mesh_initial,
                profiles,
                candidates,
                mesh_config,
                debug_context=intermediate_dir is not None,
            )
            if pixel_width != estimated_width:
                # Rare enough to be worth surfacing: it means the estimators
                # locked onto a harmonic of the true pixel width.
                logger.info(
                    "width validation: overriding estimated pixel width %s -> %s",
                    estimated_width,
                    pixel_width,
                )
            if intermediate_dir is not None and width_scores:
                lines = [
                    f"{w}\t{score:.4f}" + ("\t<- chosen" if w == pixel_width else "")
                    for w, score in sorted(width_scores.items())
                ]
                (intermediate_dir / "width_scores.txt").write_text(
                    "\n".join(lines) + "\n"
                )

    mesh_x = homogenize_lines(
        lines_x, pixel_width, profile=profile_x, mesh_config=mesh_config
    )
    mesh_y = homogenize_lines(
        lines_y, pixel_width, profile=profile_y, mesh_config=mesh_config
    )
    mesh_final = mesh_x, mesh_y

    if intermediate_dir is not None:
        edges_img = Image.fromarray(closed_edges, mode="L")
        edges_img.save(intermediate_dir / "closed_edges.png")

        if original_img is not None:
            img_with_lines = utils.overlay_mesh_lines(original_img, mesh_initial)
            img_with_lines.save(intermediate_dir / "lines.png")
            img_with_completed_lines = utils.overlay_mesh_lines(
                original_img, mesh_final
            )
            img_with_completed_lines.save(intermediate_dir / "mesh.png")

    return mesh_final, pixel_width


def compute_mesh(
    img: Image.Image,
    intermediate_dir: Path | None = None,
    pixel_width: int | None = None,
    mesh_config: MeshConfig | None = None,
    *,
    _source: Image.Image | None = None,
    diagnostics: dict | None = None,
) -> tuple[Mesh, int]:
    """Detect and complete a mesh in the supplied image's coordinate system."""
    mesh_config = mesh_config or MeshConfig()
    grey = compute_grey(img, mesh_config=mesh_config)
    profiles = compute_gradient_profiles(grey, _detection_crop(grey, mesh_config))
    inferred = (
        regular_mesh(profiles)
        if pixel_width is None and mesh_config.snap_lines
        else None
    )
    if diagnostics is not None:
        diagnostics.clear()
        diagnostics["method"] = "regular" if inferred else "anchors"
    if (
        inferred is None
        and pixel_width is None
        and mesh_config.snap_lines
        and mesh_config.validate_width
    ):
        # On a nearest-neighbor enlargement the artificial steps would
        # obscure the slope changes that identify bilinear resampling.
        source = img if _source is None else _source
        inferred = lattice_mesh(
            source,
            img.width // source.width,
            mesh_config.crop_border_pixels,
            diagnostics,
        )
        if diagnostics is not None and inferred is not None:
            diagnostics["method"] = "lattice"
    if inferred is not None and intermediate_dir is None:
        return inferred

    edges, closed_edges = edges_from_grey(grey, mesh_config=mesh_config)
    if intermediate_dir is not None:
        intermediate_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(edges).save(intermediate_dir / "edges.png")
        if inferred is not None:
            Image.fromarray(closed_edges).save(intermediate_dir / "closed_edges.png")
            overlay = utils.overlay_mesh_lines(img, inferred[0])
            overlay.save(intermediate_dir / "lines.png")
            overlay.save(intermediate_dir / "mesh.png")
            return inferred

    return compute_mesh_from_edges(
        closed_edges,
        pixel_width=pixel_width,
        intermediate_dir=intermediate_dir,
        original_img=img,
        mesh_config=mesh_config,
        profiles=profiles,
        score_image=grey,
    )


def compute_mesh_with_scaling(
    img: Image.Image,
    upscale_factor: int = 2,
    intermediate_dir: Path | None = None,
    pixel_width: int | None = None,
    mesh_config: MeshConfig | None = None,
    *,
    diagnostics: dict | None = None,
) -> tuple[Mesh, int, int]:
    """Return the mesh, scale and width in the chosen scaled image."""

    def detect(scale: int, width: int | None) -> tuple[Mesh, int]:
        return compute_mesh(
            utils.scale_img(img, scale),
            intermediate_dir=intermediate_dir,
            pixel_width=width,
            mesh_config=mesh_config,
            _source=img,
            diagnostics=diagnostics,
        )

    return with_scale_fallback(detect, upscale_factor, pixel_width)


def with_scale_fallback(
    detect: Callable[[int, int | None], tuple[Mesh, int]],
    upscale_factor: int,
    pixel_width: int | None,
) -> tuple[Mesh, int, int]:
    """Try detection at the requested scale, then at native size for trivial meshes."""
    scaled_width = pixel_width * upscale_factor if pixel_width is not None else None
    lines, width = detect(upscale_factor, scaled_width)
    if upscale_factor != 1 and is_trivial_mesh(lines):
        lines, width = detect(1, pixel_width)
        return lines, 1, width
    return lines, upscale_factor, width


def is_trivial_mesh(img_mesh: Mesh) -> bool:
    """A mesh with at most two cells along each axis warrants a retry."""
    return all(len(axis) <= 3 for axis in img_mesh)
