"""Fit independent axes in source pixels before rounding to sampling coordinates."""

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter1d

from proper_pixel_art.utils import Mesh, as_rgba

from .estimation import estimate_width_by_autocorrelation


@dataclass(frozen=True)
class AxisEvidence:
    edges: np.ndarray
    boundary: np.ndarray
    center: np.ndarray

    @property
    def scores(self) -> np.ndarray:
        return np.maximum(self.boundary, self.center)


def _strength(spectrum: np.ndarray) -> np.ndarray:
    """Compare in-phase energy both to the neighboring bins and to total energy."""
    energy = spectrum[0].real
    floor = uniform_filter1d(abs(spectrum), min(15, len(spectrum) // 3))
    # Limit amplification near a spectral null. The real part subtracts
    # evidence at the opposite phase (half a cell from the proposed cuts).
    return spectrum.real / (floor + 0.005 * energy + 1e-9) + 6 * spectrum.real / (
        energy + 1e-9
    )


def _evidence(rgba: np.ndarray, axis: int, crop: int) -> AxisEvidence:
    # Use the largest change in any premultiplied channel. First differences
    # sit on cuts. Changes of slope in a bilinear ramp sit at pixel centers.
    def project(values):
        channels = cv2.split(values)
        return cv2.max(cv2.max(*channels[:2]), cv2.max(*channels[2:])).sum(axis=0)

    a = rgba if axis == 0 else rgba.transpose(1, 0, 2)
    # Bound the signed derivative buffers, including for the transposed view.
    rows = max(1, 262144 // a.shape[1])
    first = np.zeros(a.shape[1] - 1)
    second = np.zeros(a.shape[1] - 2)
    for start in range(0, len(a), rows):
        band = np.ascontiguousarray(a[start : start + rows])
        d = cv2.subtract(band[:, 1:], band[:, :-1], dtype=cv2.CV_16S)
        first += project(abs(d))
        second += project(cv2.absdiff(d[:, 1:], d[:, :-1]))
    edges = np.pad(first / len(a), (crop + 1, crop))
    curvature = np.pad(second / len(a), (crop + 1, crop + 1))
    spectrum = np.fft.rfft(curvature)
    # Sample j is at j + 1/2. Negating favors peaks at cell centers.
    spectrum *= np.exp(-1j * np.pi * np.arange(len(spectrum)) / len(edges))
    return AxisEvidence(edges, _strength(np.fft.rfft(edges)), -_strength(spectrum))


def _trace(
    peaks: np.ndarray, prominence: np.ndarray, end: int, pitch: float
) -> np.ndarray:
    """Best path through local maxima, with missing cuts interpolated in gaps."""
    x = np.r_[0, peaks, end]
    reward = np.r_[0, np.minimum(1, prominence / np.median(prominence)), 0]
    costs = np.zeros(len(x))
    previous = np.zeros(len(x), int)
    for i in range(1, len(x)):
        # Skip up to four spurious peaks. Spanning a long gap without
        # evidence is allowed, but incurs a small cost per inferred cut.
        start = max(0, i - 5)
        w = (x[i] - x[start:i]) / pitch
        count = np.maximum(1, np.rint(w))
        cost = costs[start:i] + 4 * (w - count) ** 2 / count + 0.05 * (count - 1)
        best = np.argmin(cost)
        costs[i] = cost[best] - reward[i]
        previous[i] = start + best
    lines = [end]
    i = len(x) - 1
    while i:
        j = previous[i]
        count = max(1, round((x[i] - x[j]) / pitch))
        lines.extend(x[i] + (x[j] - x[i]) * k / count for k in range(1, count + 1))
        i = j
    return np.array(lines[::-1])


def _fit(
    axis: AxisEvidence, other: AxisEvidence, diagnostics: dict | None
) -> np.ndarray | None:
    from scipy.signal import find_peaks

    p = axis.edges
    n = len(p)
    scores = axis.scores
    peaks, props = find_peaks(p, prominence=0.06 * np.percentile(p, 99))
    prom = props["prominences"]
    sharpness = (
        np.median(1 - (p[peaks - 1] + p[peaks + 1]) / (2 * p[peaks]))
        if len(peaks)
        else 0
    )
    # A sharp step produces two curvature peaks of its own. Using those
    # as evidence for cell centers can shift the entire grid by half a cell.
    sharp = sharpness > 0.35
    if sharp:
        scores = axis.boundary.copy()
    # The Nyquist bin also picks up alternating compression artifacts.
    if n % 2 == 0 and scores[-1] < 8:
        scores[-1] *= 0.5
    # Frequency k represents exactly k cells across this axis. Agreement
    # about pitch helps disambiguate harmonics without imposing square cells.
    corresponding = np.rint(np.arange(len(scores)) * len(other.edges) / n).astype(int)
    support = np.where(
        corresponding >= 4,
        np.maximum(0, other.scores.take(corresponding, mode="clip")),
        0,
    )
    combined = scores + 0.45 * support
    combined[:4] = 0
    i = int(np.argmax(combined))
    if i < 4:
        return None
    confidence = scores[i]
    if diagnostics is not None:
        diagnostics.update(
            edges=p, scores=combined, uniform_pitch=n / i, confidence=confidence
        )
    if len(peaks) >= 4:
        gaps = np.diff(peaks)
        median = np.median(gaps)
        close = gaps[abs(gaps - median) <= 0.45 * median]
        regularity = len(close) / len(gaps)
        # A coherent peak train can survive local drift that spreads
        # the fundamental over many bins. Compare phase at observed cuts.
        if regularity > 0.60 and sharp:
            pitch = float(np.mean(close))
            phase = np.average(np.cos(2 * np.pi * peaks * i / n), weights=np.sqrt(prom))
            if diagnostics is not None:
                diagnostics.update(gap_pitch=pitch, phase=phase)
            drift = phase < 0.85 and (confidence < 7 or sharpness > 0.8)
            harmonic = (
                abs(n / i / pitch - 1) > 0.22 and regularity > 0.85 and sharpness > 0.7
            )
            if drift or harmonic:
                if diagnostics is not None:
                    diagnostics["placement"] = "adaptive"
                return _trace(peaks, prom, n, pitch)
    if confidence < 2 and (confidence < 0.5 or support[i] < 1.5):
        return None
    if diagnostics is not None:
        diagnostics["placement"] = "uniform"
    return np.linspace(0, n, i + 1)


def _conflicts(profiles, axes, pitches) -> bool:
    """Defer to local anchors when a common period contradicts the fit.

    Compare cuts against their half-cell shifts over the entire mesh.
    Smooth ramps can have weak boundary evidence on both axes. Only
    challenge an estimate when at least one axis has clear steps.
    """
    periods = [estimate_width_by_autocorrelation(p) for p in profiles]
    if None in periods or max(periods) > 1.25 * min(periods):
        return False
    phases = []
    for profile, lines in zip(profiles, axes, strict=True):
        position = np.interp(np.arange(len(profile)), lines, np.arange(len(lines)))
        phases.append(np.average(np.cos(2 * np.pi * position), weights=profile))
    subdivided = any(
        period > 1.5 * pitch for period, pitch in zip(periods, pitches, strict=True)
    )
    return max(phases) > 0.25 and (
        min(phases) < 0 or (subdivided and min(phases) < 0.75)
    )


def lattice_mesh(
    image: Image.Image, scale: int, border: int, diagnostics: dict | None = None
) -> tuple[Mesh, int] | None:
    crop = (border + scale - 1) // scale
    if min(image.size) - 2 * crop < 10:
        return None
    rgba = np.asarray(as_rgba(image).convert("RGBa"))
    if crop:
        rgba = rgba[crop:-crop, crop:-crop]
    x, y = (_evidence(rgba, axis, crop) for axis in (0, 1))
    axes = []
    for name, a, b in (("x", x, y), ("y", y, x)):
        info = diagnostics.setdefault(name, {}) if diagnostics is not None else None
        lines = _fit(a, b, info)
        if lines is None:
            return None
        axes.append(np.rint(lines).astype(int))
    pitches = [
        size / (len(lines) - 1) for size, lines in zip(image.size, axes, strict=True)
    ]
    if max(pitches) > 3 * min(pitches) or _conflicts((x.edges, y.edges), axes, pitches):
        if diagnostics is not None:
            diagnostics["rejected_pitches"] = pitches
        return None
    if diagnostics is not None:
        diagnostics["pitches"] = pitches
    return ((axes[0] * scale).tolist(), (axes[1] * scale).tolist()), round(
        pitches[0] * scale
    )
