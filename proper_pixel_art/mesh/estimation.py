"""Estimate pixel spacing from anchor gaps and projection profiles."""

import numpy as np

from proper_pixel_art.config import MeshConfig
from proper_pixel_art.utils import Lines, Mesh


def get_pixel_width(
    line_collection: list[Lines],
    trim_outlier_fraction: float,
) -> int:
    """
    Takes list of line coordinates, and outlier fraction.
    Returns the predicted pixel width by filtering outliers and taking the median.
    We assume the grid spacing is consistent across all sets of lines,
    then all grid spacings are concatenated.

    The resulting width does not have to be perfect because the color of the pixels
    is determined by which color is mostly in the corresponding cells.

    This method could be generalized to cases when the pixel size in the x direction
    is different from the y direction, then the width of each direction
    would have to be calculated separately.
    """
    all_gaps = []
    for lines in line_collection:
        gap = np.diff(lines)
        all_gaps.append(gap)
    gaps = np.concatenate(all_gaps)

    # Filter lower and upper percentile
    low = np.percentile(gaps, 100 * trim_outlier_fraction)
    hi = np.percentile(gaps, 100 * (1 - trim_outlier_fraction))
    middle = gaps[(gaps >= low) & (gaps <= hi)]
    if len(middle) == 0:
        # fallback to median of all gaps
        middle = gaps

    return int(np.round(np.median(middle)))


def _profile_peaks(profile: np.ndarray, fraction: float) -> np.ndarray:
    """Return one coordinate per local maximum, including flat tops."""
    # Each pair of consecutive changes bounds a constant run. Round its
    # midpoint up: a hard edge at x gives equal responses at x-1 and x.
    changes = np.flatnonzero(profile[1:] != profile[:-1])
    left, right = changes[:-1] + 1, changes[1:]
    height = profile[left]
    peaks = (
        (height > fraction * profile.max())
        & (height > profile[left - 1])
        & (height > profile[right + 1])
    )
    return ((left + right + 1) // 2)[peaks]


def regular_mesh(profiles: tuple[np.ndarray, np.ndarray]) -> tuple[Mesh, int] | None:
    """Recover an exact lattice only when period and peak locations agree.

    A common period alone can hide local drift. Require each axis's strong
    edges to share an offset modulo that period, allowing missing edges.
    """
    periods = [estimate_width_by_autocorrelation(p) for p in profiles]
    width = periods[0]
    if width is None or periods[1] != width:
        return None
    axes = []
    for profile in profiles:
        peaks = _profile_peaks(profile, 0.5)
        if len(peaks) < 2 or np.any(np.diff(peaks) % width):
            return None
        first = int(peaks[0]) % width or width
        axes.append([0, *range(first, len(profile), width), len(profile)])
    return (axes[0], axes[1]), width


def estimate_width_from_profile(
    profile: np.ndarray,
    peak_threshold_fraction: float = 0.2,
    min_peak_distance: int = 3,
) -> int | None:
    """
    Estimate the pixel width as the median spacing between local peaks of a
    gradient projection profile. Peaks below ``peak_threshold_fraction`` of the
    profile maximum are ignored and peaks closer than ``min_peak_distance``
    are merged. Returns None when the profile has no usable peak structure
    (e.g. a flat profile).
    """
    if profile.size < 3:
        return None
    peaks = _profile_peaks(profile, peak_threshold_fraction)
    if len(peaks) < 2:
        return None
    merged = [peaks[0]]
    for peak in peaks[1:]:
        if peak - merged[-1] >= min_peak_distance:
            merged.append(peak)
    if len(merged) < 2:
        return None
    return int(round(float(np.median(np.diff(merged)))))


def estimate_width_by_autocorrelation(
    profile: np.ndarray,
    min_lag: int = 2,
    min_correlation: float = 0.2,
) -> int | None:
    """
    Estimate the pixel width as the period of a gradient projection profile
    via autocorrelation. Unlike :func:`estimate_width_from_profile` this does
    not need clean discrete peaks — the period is recovered even with missing
    or noisy peaks. The first local maximum of the normalized autocorrelation
    at lag >= ``min_lag`` that exceeds ``min_correlation`` is taken (the first
    qualifying peak, not the global maximum, so the fundamental period wins
    over its 2x/3x harmonics). Returns None when no such peak exists.
    """
    if profile.size < 2 * min_lag + 2:
        return None
    signal = profile.astype(np.float64) - float(profile.mean())
    if not np.any(signal):
        return None
    n = signal.size
    # FFT-based autocorrelation, zero-padded so it is linear (not circular).
    fft_size = 1 << int(np.ceil(np.log2(2 * n - 1)))
    spectrum = np.fft.rfft(signal, fft_size)
    autocorr = np.fft.irfft(spectrum * np.conj(spectrum), fft_size)[:n]
    if autocorr[0] <= 0:
        return None
    autocorr /= autocorr[0]
    for lag in range(min_lag, n // 2):
        is_local_max = (
            autocorr[lag] > autocorr[lag - 1] and autocorr[lag] >= autocorr[lag + 1]
        )
        if is_local_max and autocorr[lag] >= min_correlation:
            return lag
    return None


def estimate_axis_width(
    lines: Lines,
    peak_estimate: int | None,
    auto_estimate: int | None,
    mesh_config: MeshConfig | None = None,
) -> int | None:
    """
    Estimate the pixel width along a single axis.

    Prefers the Hough gap median when the axis has enough detected gaps for a
    stable estimate (only gaps between interior detections count); otherwise falls back to the profile peak-spacing estimate,
    then to the autocorrelation estimate. ``peak_estimate`` and
    ``auto_estimate`` are the precomputed
    :func:`estimate_width_from_profile` / :func:`estimate_width_by_autocorrelation`
    results for this axis (``None`` when unavailable), passed in so the caller
    can reuse them elsewhere. Returns None when no estimator produces a width.
    """
    mesh_config = mesh_config or MeshConfig()
    # A clipped outer cell is coverage, not evidence of a period.
    lines = lines[1:-1]
    num_gaps = max(len(lines) - 1, 0)
    if num_gaps >= mesh_config.profile_width_min_gaps:
        return get_pixel_width(
            [lines], trim_outlier_fraction=mesh_config.trim_outlier_fraction
        )
    if peak_estimate is not None:
        return peak_estimate
    return auto_estimate


def resolve_pixel_width(
    width_x: int | None,
    width_y: int | None,
    mesh_config: MeshConfig | None = None,
) -> int | None:
    """
    Reconcile per-axis width estimates into a single width (pixels are assumed
    square). When both axes agree within ``max_axis_width_ratio`` the rounded
    mean is used; on larger disagreement the larger estimate is distrusted
    (weak edge signal on an axis inflates its gaps) and the smaller wins.
    With one estimate available it is used directly; with none, None.
    """
    mesh_config = mesh_config or MeshConfig()
    if width_x is None:
        return width_y
    if width_y is None:
        return width_x
    smaller, larger = min(width_x, width_y), max(width_x, width_y)
    if smaller > 0 and larger / smaller > mesh_config.max_axis_width_ratio:
        return smaller
    return int(round((width_x + width_y) / 2))
