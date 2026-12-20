"""Image evidence for mesh estimation in full scaled coordinates."""

import cv2
import numpy as np
from PIL import Image

from proper_pixel_art import colors
from proper_pixel_art.config import MeshConfig
from proper_pixel_art.utils import Lines, Mesh, as_rgba


def close_edges(edges: np.ndarray, kernel_size: int) -> np.ndarray:
    """
    Apply a morphological closing to fill small gaps in edge map.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    return closed


def cluster_lines(lines: Lines, threshold: int) -> Lines:
    """Remove lines that are too close to each other by clustering near values"""
    if not lines:
        return []
    lines = sorted(lines)
    clusters = [[lines[0]]]
    for p in lines[1:]:
        if abs(p - clusters[-1][-1]) <= threshold:
            clusters[-1].append(p)
        else:
            clusters.append([p])
    return [int(np.median(cluster)) for cluster in clusters]


def detect_mesh_lines(edges: np.ndarray, mesh_config: MeshConfig | None = None) -> Mesh:
    """
    - Use Hough line transformation to detect the pixel edges.
    - Only keep lines that are close to vertical or horizontal
    - Cluster the lines so they aren't too close
    Return:
    - two lists: x-coordinates (vertical lines) and y-coordinates (horizontal lines)
    """
    mesh_config = mesh_config or MeshConfig()
    hough = mesh_config.hough
    hough_lines = cv2.HoughLinesP(
        edges,
        hough.rho,
        hough.theta_rad,
        hough.threshold,
        minLineLength=hough.min_line_len,
        maxLineGap=hough.max_line_gap,
    )

    height, width = edges.shape
    lines_x, lines_y = [], []
    if hough_lines is None:
        return [0, width], [0, height]

    angle_threshold_deg = mesh_config.angle_threshold_deg
    # Loop over all detected lines, only keep the ones that are close to vertical or horizontal.
    for x1, y1, x2, y2 in hough_lines.reshape(-1, 4):
        dx, dy = x2 - x1, y2 - y1
        angle = abs(np.arctan2(dy, dx))
        # vertical if angle > 90-threshold, horizontal if angle < threshold
        if angle > np.deg2rad(90 - angle_threshold_deg):
            lines_x.append(round((x1 + x2) / 2))
        elif angle < np.deg2rad(angle_threshold_deg):
            lines_y.append(round((y1 + y2) / 2))

    def bounded(lines: Lines, end: int) -> Lines:
        # Outer boundaries are exclusive coverage limits. Keep them pinned
        # even if a noisy edge lands within clustering distance.
        interior = cluster_lines(
            [v for v in lines if 0 < v < end], mesh_config.cluster_threshold
        )
        return [0, *interior, end]

    return bounded(lines_x, width), bounded(lines_y, height)


def compute_grey(img: Image.Image, mesh_config: MeshConfig | None = None) -> np.ndarray:
    """Clamp transparent noise using the detector's fixed alpha threshold."""
    rgba = as_rgba(img)
    rgb = rgba if rgba.getextrema()[3][0] == 255 else colors.clamp_alpha(rgba)
    grey = np.asarray(rgb.convert("L"))
    # Equal-luminance colors can hide the entire grid. Use the channel with
    # the most contrast only when luminance has no signal in the detector area.
    crop = _detection_crop(grey, mesh_config or MeshConfig())
    interior = grey[crop:-crop, crop:-crop] if crop else grey
    if np.ptp(interior) == 0:
        area = (
            rgb.crop((crop, crop, rgb.width - crop, rgb.height - crop)) if crop else rgb
        )
        ranges = [hi - lo for lo, hi in area.getextrema()[:3]]
        if max(ranges):
            return np.asarray(rgb.getchannel(int(np.argmax(ranges))))
    return grey


def _detection_crop(grey: np.ndarray, config: MeshConfig) -> int:
    """Keep a usable detector area on small images, even on scale-1 fallback."""
    return min(config.crop_border_pixels, max(0, (min(grey.shape) - 3) // 2))


def compute_gradient_profiles(
    grey: np.ndarray, crop: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Project central differences, excluding noisy borders from evidence only."""
    if crop:
        px, py = compute_gradient_profiles(grey[crop:-crop, crop:-crop])
        return np.pad(px, crop), np.pad(py, crop)
    g = grey if grey.dtype == np.uint8 else grey.astype(np.float64)
    height, width = g.shape
    profile_x = np.zeros(width)
    profile_y = np.zeros(height)
    if width >= 3:
        profile_x[1:-1] = cv2.absdiff(g[:, 2:], g[:, :-2]).sum(axis=0)
    if height >= 3:
        profile_y[1:-1] = cv2.absdiff(g[2:, :], g[:-2, :]).sum(axis=1)
    return profile_x, profile_y


def edges_from_grey(
    grey: np.ndarray,
    mesh_config: MeshConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run Canny edge detection on a grayscale array and close small gaps in the
    result with a morphological closing.

    Args:
        grey: Grayscale array from :func:`compute_grey`
        mesh_config: Tunable mesh-detection parameters (Canny, closing, ...)

    Returns:
        Tuple of (raw Canny edges, closed edges), both uint8 with values 0/255.
        Callers that visualize the detection step need the raw edges; the mesh
        pipeline itself only uses the closed ones.
    """
    mesh_config = mesh_config or MeshConfig()
    crop = _detection_crop(grey, mesh_config)
    interior = grey[crop:-crop, crop:-crop] if crop else grey
    edges = cv2.Canny(interior, *mesh_config.canny_thresholds)
    closed_edges = close_edges(edges, kernel_size=mesh_config.closure_kernel_size)
    if crop:
        return np.pad(edges, crop), np.pad(closed_edges, crop)
    return edges, closed_edges
