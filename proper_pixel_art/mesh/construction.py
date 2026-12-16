"""Snap detected anchors and partition gaps into individual cells."""

import numpy as np

from proper_pixel_art.config import MeshConfig
from proper_pixel_art.utils import Lines

from .detection import cluster_lines


def _snap_line_to_profile(
    profile: np.ndarray,
    target: int,
    window: int,
    min_strength: float,
    low: int,
    high: int,
) -> int:
    """Snap one interpolated line to the strongest profile peak near ``target``.

    The result is confined to ``[low, high]`` so lines stay strictly increasing
    and inside their section. Falls back to the (clamped) even-spacing position
    when no peak exceeds ``min_strength``.
    """
    low = max(low, 0)
    high = min(high, profile.size - 1)
    if low > high:
        return target
    clamped_target = min(max(target, low), high)
    start = max(target - window, low)
    end = min(target + window, high)
    if start > end:
        return clamped_target
    segment = profile[start : end + 1]
    max_val = float(segment.max())
    if max_val > min_strength:
        # A [-1, 0, 1] gradient kernel responds equally at a hard boundary
        # and one position before it; break ties toward the target so the
        # line does not drift systematically to the left.
        peaks = start + np.flatnonzero(segment == max_val)
        return int(peaks[np.abs(peaks - clamped_target).argmin()])
    return clamped_target


def snap_anchor_lines(
    lines: Lines,
    profile: np.ndarray,
    mesh_config: MeshConfig | None = None,
) -> Lines:
    """Snap Hough-detected (anchor) lines to the strongest profile peak within
    ``anchor_snap_window`` pixels.

    Detected lines carry small localization error (Hough accumulator
    resolution, cluster medians); aligning them with gradient evidence before
    width estimation and homogenization improves both the gap statistics and
    the final mesh. The two border lines are never moved, and interior lines
    that snapping pulls together are re-clustered with the borders pinned.
    """
    mesh_config = mesh_config or MeshConfig()
    window = mesh_config.anchor_snap_window
    if window <= 0 or len(lines) < 3 or profile.size == 0:
        return lines
    min_strength = mesh_config.snap_strength_threshold * float(profile.mean())
    first, last = lines[0], lines[-1]
    snapped = [first]
    for index in range(1, len(lines) - 1):
        # Sequential low/high bounds keep the lines strictly increasing.
        snapped.append(
            _snap_line_to_profile(
                profile,
                lines[index],
                window,
                min_strength,
                low=snapped[-1] + 1,
                high=lines[index + 1] - 1,
            )
        )
    interior = cluster_lines(snapped[1:], threshold=mesh_config.cluster_threshold)
    interior = [line for line in interior if first < line < last]
    return [first, *interior, last]


def _gap_pixel_count(
    gap: int | float, pixel_width: int, split_leftover_fraction: float
) -> int:
    """Number of pixels a gap of ``gap`` is partitioned into: a leftover of at
    least ``split_leftover_fraction`` of a pixel width earns an extra line
    (0.5 is plain rounding; lower splits oversized cells more eagerly)."""
    return int(gap / pixel_width + (1.0 - split_leftover_fraction))


def _partition_gap(
    left: int,
    right: int,
    num_pixels: int,
    profile: np.ndarray | None,
    window: int,
    min_strength: float,
    snap: bool,
) -> Lines:
    """Evenly spaced interior lines splitting ``(left, right)`` into
    ``num_pixels`` cells, excluding the ``left`` anchor and ``right`` bound.

    With ``snap`` set, each line is pulled to the strongest nearby profile
    peak, bounded below by the previous line and above by ``right - 1`` so the
    result stays strictly increasing inside the gap. ``_snap_line_to_profile``
    returns an unclamped target when those bounds cross, so lines that would
    not advance are dropped rather than appended.
    """
    gap_pixel_width = (right - left) / num_pixels
    lines: Lines = []
    for n in range(1, num_pixels):
        previous = lines[-1] if lines else left
        target = left + int(n * gap_pixel_width)
        if snap:
            target = _snap_line_to_profile(
                profile,
                target,
                window,
                min_strength,
                low=previous + 1,
                high=right - 1,
            )
        if target > previous:
            lines.append(target)
    return lines


def _split_oversized_gaps(
    lines: Lines,
    pixel_width: int,
    profile: np.ndarray,
    window: int,
    min_strength: float,
    split_leftover_fraction: float,
) -> Lines:
    """Insert extra (snapped) lines into any gap left wider than
    ``(1 + split_leftover_fraction) * pixel_width``.

    Even spacing never produces such gaps, but snapping can displace two
    neighboring lines apart, leaving a cell that clearly spans multiple
    pixels. Existing lines are never moved. Repeats until no gap qualifies
    (bounded: every pass strictly adds lines).
    """
    while True:
        result: Lines = []
        for left, right in zip(lines[:-1], lines[1:], strict=True):
            result.append(left)
            num_pixels = _gap_pixel_count(
                right - left, pixel_width, split_leftover_fraction
            )
            if num_pixels < 2:
                continue
            result.extend(
                _partition_gap(
                    left, right, num_pixels, profile, window, min_strength, snap=True
                )
            )
        result.append(lines[-1])
        if len(result) == len(lines):
            return result
        lines = result


def homogenize_lines(
    lines: Lines,
    pixel_width: int,
    profile: np.ndarray | None = None,
    mesh_config: MeshConfig | None = None,
) -> Lines:
    """
    Given sorted line coords and pixel width,
    further partition those line coordinates to approximately even spacing.

    When ``profile`` (a 1-D gradient projection profile along the same axis)
    is provided and ``mesh_config.snap_lines`` is enabled, each interpolated
    line is snapped to the strongest nearby profile peak, so the mesh tracks
    grids that drift between detected lines. Detected (anchor) lines are never
    moved, and gaps that snapping leaves wider than
    ``(1 + split_leftover_fraction)`` pixels are split with extra lines.
    With ``profile=None`` the plain even-spacing behavior applies.
    """
    mesh_config = mesh_config or MeshConfig()
    snap = profile is not None and mesh_config.snap_lines and profile.size > 0
    window, min_strength = 0, 0.0  # unused unless snapping
    if snap:
        window = max(
            round(mesh_config.snap_search_window_ratio * pixel_width),
            mesh_config.snap_min_search_window,
        )
        min_strength = mesh_config.snap_strength_threshold * float(profile.mean())

    complete_lines = [lines[0]]
    for left, right in zip(lines, lines[1:], strict=False):
        num_pixels = _gap_pixel_count(
            right - left, pixel_width, mesh_config.split_leftover_fraction
        )
        if num_pixels == 0:
            continue
        if left != lines[0]:
            complete_lines.append(left)
        complete_lines.extend(
            _partition_gap(left, right, num_pixels, profile, window, min_strength, snap)
        )
    complete_lines.append(lines[-1])

    if snap and len(complete_lines) >= 2:
        complete_lines = _split_oversized_gaps(
            complete_lines,
            pixel_width,
            profile,
            window,
            min_strength,
            mesh_config.split_leftover_fraction,
        )

    return complete_lines
