"""Validate candidate pixel widths by within-cell variance."""

import numpy as np

from proper_pixel_art.config import MeshConfig
from proper_pixel_art.utils import Mesh

from .construction import homogenize_lines


def score_mesh(grey: np.ndarray, mesh: Mesh) -> float:
    """
    Score a mesh by the mean within-cell variance of a grayscale image (lower
    is better). A mesh aligned with the true pixel grid encloses flat cells;
    a misaligned or wrong-width mesh straddles pixel boundaries and mixes
    colors within cells. Pixels outside the outer mesh lines are ignored.

    ``grey`` may also be a (frames, height, width) stack (video): each frame
    is scored against the same mesh with its own cells, so temporal color
    changes don't dilute the spatial variance the score measures.
    """
    stack = grey if grey.ndim == 3 else grey[None]
    height, width = grey.shape[-2:]
    # Clipping can collapse cells outside the image. Drop empty intervals
    # before reduceat, which otherwise treats them as one-element slices.
    xs = np.unique(np.clip(mesh[0], 0, width)).astype(np.intp)
    ys = np.unique(np.clip(mesh[1], 0, height)).astype(np.intp)
    if len(xs) < 2 or len(ys) < 2:
        return float("inf")
    counts = np.diff(ys)[:, None] * np.diff(xs)

    def cell_sums(values: np.ndarray) -> np.ndarray:
        # Reduce along each axis instead of building a full image of cell IDs
        # and gathering every pixel again for each candidate width.
        bands = np.add.reduceat(values, ys[:-1] - ys[0], axis=0, dtype=np.float64)
        return np.add.reduceat(bands, xs[:-1] - xs[0], axis=1)

    total = 0.0
    for frame in stack:
        values = frame[ys[0] : ys[-1], xs[0] : xs[-1]]
        sums = cell_sums(values)
        squares = cell_sums(np.square(values, dtype=np.float64))
        variance = squares / counts - (sums / counts) ** 2
        total += float((variance * counts).sum())
    return total / (len(stack) * int(counts.sum()))


def select_pixel_width(
    grey: np.ndarray,
    mesh_initial: Mesh,
    profiles: tuple[np.ndarray, np.ndarray] | None,
    candidates: list[int],
    mesh_config: MeshConfig | None = None,
    *,
    debug_context: bool = False,
) -> tuple[int, dict[int, float]]:
    """
    Validate the estimated pixel width (``candidates[0]``) by reconstruction
    error, correcting it only on clear evidence.

    Each candidate is used to build a full mesh via ``homogenize_lines`` and
    scored with :func:`score_mesh`; the decision compares only the estimator-
    backed ``candidates`` — smaller widths always score lower (smaller cells
    average away noise, antialiasing and smooth shading, without bound on
    smooth content), so a width no estimator produced is never adopted no
    matter how well it scores. The estimate is kept unless it scores more
    than ``(1 + width_keep_tolerance)`` times the best candidate; a
    genuine harmonic lock-on (mesh cells spanning several true pixels) mixes
    distinct pixel colors and fails that check, in which case the largest
    candidate scoring within ``(1 + width_replace_tolerance)`` of the best
    replaces it (largest-first avoids collapsing toward the small-cell
    advantage). With no acceptable replacement the estimate is kept.

    Only the estimator-backed candidates affect the decision. When
    ``debug_context`` is set, each candidate's ``+-1/double/half`` neighborhood
    is additionally scored purely to enrich the returned scores for the debug
    output; those neighbors never change the chosen width. Without debug
    context, scoring is skipped if no eligible alternative can change the
    estimate.

    Returns the chosen width and the scores of all widths evaluated.
    """
    mesh_config = mesh_config or MeshConfig()
    height, width = grey.shape[-2:]
    max_width = min(height, width) // 2
    eligible = sorted(w for w in set(candidates) if 2 <= w <= max_width)
    if not eligible:
        return candidates[0], {}
    if not debug_context and not any(w != candidates[0] for w in eligible):
        return candidates[0], {}
    valid = eligible
    if debug_context:
        context: set[int] = set()
        for candidate in eligible:
            context.update(
                {candidate - 1, candidate + 1, candidate * 2, candidate // 2}
            )
        valid = sorted(set(eligible) | {w for w in context if 2 <= w <= max_width})

    lines_x, lines_y = mesh_initial
    profile_x, profile_y = profiles if profiles is not None else (None, None)
    scores: dict[int, float] = {}
    for w in valid:
        mesh_candidate = (
            homogenize_lines(
                list(lines_x), w, profile=profile_x, mesh_config=mesh_config
            ),
            homogenize_lines(
                list(lines_y), w, profile=profile_y, mesh_config=mesh_config
            ),
        )
        scores[w] = score_mesh(grey, mesh_candidate)

    estimate = candidates[0]
    best_score = min(scores[w] for w in eligible)
    keep_threshold = (1.0 + mesh_config.width_keep_tolerance) * best_score
    if estimate in scores and scores[estimate] <= keep_threshold:
        return estimate, scores
    # The estimate is decisively worse than another estimator's width;
    # replace it with the largest such width scoring close to the best.
    replace_threshold = (1.0 + mesh_config.width_replace_tolerance) * best_score
    for w in sorted(eligible, reverse=True):
        if scores[w] <= replace_threshold:
            return w, scores
    return estimate, scores  # no acceptable replacement: keep the estimate
