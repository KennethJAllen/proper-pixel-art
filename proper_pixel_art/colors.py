"""Handles image colors logic"""

from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor
from scipy.cluster import hierarchy

from proper_pixel_art.config import ColorConfig, DominantConfig
from proper_pixel_art.utils import as_rgba

RGB = tuple[int, int, int]
RGBA = tuple[int, int, int, int]


def _rgb_dist(a: RGB, b: RGB) -> int:
    """Naive color distance"""
    dr, dg, db = a[0] - b[0], a[1] - b[1], a[2] - b[2]
    return dr**2 + dg**2 + db**2


def top_opaque_colors(
    img: Image.Image,
    color_config: ColorConfig | None = None,
) -> list[RGB]:
    """Return the most common opaque colors (RGB) up to
    ``color_config.top_colors_limit``."""
    color_config = color_config or ColorConfig()
    rgba = img.convert("RGBA")
    rgba.thumbnail(color_config.thumbnail_size)  # speed and de-noise tiny details
    counts = Counter()
    for r, g, b, a in rgba.get_flattened_data():
        if a >= color_config.alpha_threshold:
            counts[(r, g, b)] += 1
    return [c for c, _ in counts.most_common(color_config.top_colors_limit)]


DEFAULT_BACKGROUND_CANDIDATES: list[RGB] = [
    (0, 255, 255),  # cyan
    (255, 255, 255),  # white
    (255, 0, 0),  # red
    (0, 255, 0),  # green
    (0, 0, 255),  # blue
    (255, 255, 0),  # yellow
    (255, 0, 255),  # magenta
    (255, 128, 0),  # orange
    (128, 0, 255),  # violet
    (0, 128, 255),  # sky
    (0, 255, 128),  # mint
    (255, 0, 128),  # pink
]


def pick_background(colors: list[RGB], candidates: list[RGB] | None = None) -> RGB:
    """
    Pick the candidate farthest from the common colors.
    Used for choosing the color of pixels with alpha to avoid clashing
    with the actual colors in the image
    """
    background_color_candidates = candidates or DEFAULT_BACKGROUND_CANDIDATES

    if not colors:
        return (255, 255, 255)
    best, best_score = background_color_candidates[0], -1
    for color_candidate in background_color_candidates:
        score = min(_rgb_dist(color_candidate, c) for c in colors)
        if score > best_score:
            best, best_score = color_candidate, score
    return best


def clamp_alpha(
    image: Image.Image,
    color_config: ColorConfig | None = None,
    mode: str = "RGB",
    background_hex: str | None = None,
) -> Image.Image:
    """
    Replace pixels with alpha < ``color_config.alpha_threshold`` by a background
    color. If background_hex is None, choose a color far from the most common
    image colors.
    mode: 'RGB' or 'L'
    """
    if mode not in ("RGB", "L"):
        raise ValueError("mode must be 'RGB' or 'L'")
    color_config = color_config or ColorConfig()

    if background_hex is None:
        common = top_opaque_colors(image, color_config)
        bg_rgb = pick_background(common, candidates=color_config.background_candidates)
    else:
        bg_rgb = ImageColor.getrgb(background_hex)

    base = image.convert(mode)
    alpha = image.getchannel("A")
    alpha_threshold = color_config.alpha_threshold
    mask = alpha.point(lambda p: 255 if p >= alpha_threshold else 0)

    background = Image.new("RGB", image.size, bg_rgb).convert(mode)

    return Image.composite(base, background, mask)


def extract_and_scale_alpha(image: Image.Image, scale_factor: int = 1) -> np.ndarray:
    """
    Extract alpha channel from an RGBA image and scale it.

    Args:
        image: RGBA PIL Image
        scale_factor: Integer scale factor for resizing (default 1 = no scaling)

    Returns:
        Numpy array of alpha channel values (uint8), scaled if scale_factor != 1
    """
    alpha = as_rgba(image).getchannel("A")
    if scale_factor != 1:
        alpha = alpha.resize(
            (alpha.width * scale_factor, alpha.height * scale_factor),
            Image.Resampling.NEAREST,
        )
    return np.asarray(alpha)


def dominant_rgb_by_binning(rgb_pixels: np.ndarray, bin_size: int) -> RGB:
    """
    Find the dominant color of ``rgb_pixels`` using offset binning.

    RGB space is split into bins of width ``bin_size`` along two grids: a
    standard grid and one shifted by half a bin. Whichever grid yields the
    larger single bin wins, and the median color of that bin is returned. The
    two grids avoid boundary artifacts: colors straddling one grid's boundary
    fall together in the other.

    For <=3 pixels, binning is skipped and the single value (or median) is
    returned directly.

    Args:
        rgb_pixels: shape (N, 3), dtype=uint8 - flat array of RGB values.

    Returns:
        RGB tuple of the representative color.
    """
    # Edge cases for small pixel counts - binning doesn't make sense
    if len(rgb_pixels) == 1:
        r, g, b = rgb_pixels[0]
        return (int(r), int(g), int(b))
    if len(rgb_pixels) <= 3:
        median = np.median(rgb_pixels, axis=0).astype(np.uint8)
        return (int(median[0]), int(median[1]), int(median[2]))

    # Number of bins per channel given the bin size (5 for the default size of 52)
    num_bins = 255 // bin_size + 1

    # Grid 1: standard binning (boundaries at 0, bin_size, 2*bin_size, ...)
    # Widen before encoding three channels into one integer. With small valid
    # bin sizes, multiplying uint8 bin coordinates would otherwise overflow.
    bins1 = rgb_pixels.astype(np.int64) // bin_size
    indices1 = bins1[:, 0] * num_bins**2 + bins1[:, 1] * num_bins + bins1[:, 2]
    counts1 = np.bincount(indices1, minlength=num_bins**3)
    dominant1 = np.argmax(counts1)
    max_count1 = counts1[dominant1]

    # Grid 2: offset binning (grid 1 shifted by half a bin)
    # Widen before adding so bright values don't wrap around in uint8, then clamp
    offset = bin_size // 2
    bins2 = np.minimum(rgb_pixels.astype(np.int64) + offset, 255) // bin_size
    indices2 = bins2[:, 0] * num_bins**2 + bins2[:, 1] * num_bins + bins2[:, 2]
    counts2 = np.bincount(indices2, minlength=num_bins**3)
    dominant2 = np.argmax(counts2)
    max_count2 = counts2[dominant2]

    # Use the grid with the larger dominant cluster
    mask = indices1 == dominant1 if max_count1 >= max_count2 else indices2 == dominant2

    dominant_pixels = rgb_pixels[mask]

    # Return median of dominant bin (robust to outliers within bin)
    return tuple(np.median(dominant_pixels, axis=0).astype(np.uint8))


# Unseen colors are matched against representatives in chunks of this many
# colors at a time to bound the broadcast (chunk x reps) arrays.
_NEAREST_CHUNK = 512


class ColorMerger:
    """Merge near-duplicate colors of small (output-resolution) images.

    In the skip-quantization path each cell independently picks a
    binned-median color, so logically-identical colors come out a few RGB
    units apart (visible speckle in flat areas). Colors are grouped by scipy
    agglomerative clustering cut at ``distance`` (Euclidean RGB), and every
    color maps to its cluster's most frequent member, so flat areas collapse
    to one color. With the default ``"complete"`` linkage criterion every
    cluster's diameter is bounded by ``distance``; ``"single"`` chain-merges
    more aggressively, ``"average"`` sits in between.

    Inputs with more than ``max_colors`` unique colors are fitted on the most
    frequent ones only, bounding memory: hierarchy.linkage materializes all
    N*(N-1)/2 pairwise distances (float64), which is unbounded in the video
    path where noisy inputs can keep tens of thousands of unique colors
    (~10 GB at 50k; ~64 MB at the default cap). The rare remainder snaps to
    the nearest representative within ``distance`` at apply time, else passes
    through unchanged.

    Fit/apply are split so video frames share one mapping (no flicker):
    fit once on the sampled frames, apply to every frame.
    """

    def __init__(
        self,
        dominant: DominantConfig | None = None,
        alpha_threshold: int | None = None,
    ):
        dominant = dominant or DominantConfig()
        self.distance = dominant.merge_distance
        self.distance_sq = self.distance * self.distance
        self.linkage = dominant.merge_linkage
        self.max_colors = dominant.max_linkage_colors
        self.alpha_threshold = (
            ColorConfig().alpha_threshold
            if alpha_threshold is None
            else alpha_threshold
        )
        self.representatives: list[RGB] = []
        self._mapping: dict[RGB, RGB] = {}

    def _nearest_representatives(self, unseen: np.ndarray) -> np.ndarray:
        """Map each color in ``unseen`` (K x 3 int) to the nearest
        representative within ``distance``, else keep it unchanged."""
        if not self.representatives:
            return unseen
        reps = np.array(self.representatives, dtype=np.int32)
        result = unseen.copy()
        for start in range(0, len(unseen), _NEAREST_CHUNK):
            chunk = unseen[start : start + _NEAREST_CHUNK].astype(np.int32)
            # Squared RGB distance is at most 3 * 255**2. Accumulate one
            # channel at a time to avoid a large three-channel temporary.
            dist_sq = np.zeros((len(chunk), len(reps)), dtype=np.int32)
            for channel in range(3):
                dist_sq += (chunk[:, None, channel] - reps[:, channel]) ** 2
            nearest = np.argmin(dist_sq, axis=1)
            within = dist_sq[np.arange(len(chunk)), nearest] <= self.distance_sq
            result[start : start + _NEAREST_CHUNK][within] = reps[nearest[within]]
        return result

    def fit(self, images: list[Image.Image]) -> "ColorMerger":
        """Build the color mapping from the opaque pixels of small images."""
        counts: Counter = Counter()
        for image in images:
            pixels = np.asarray(as_rgba(image)).reshape(-1, 4)
            # int() the components so the Counter's tuple keys are plain
            # Python ints, matching the .astype(int) keys apply() looks up
            opaque = pixels[pixels[:, 3] >= self.alpha_threshold][:, :3].astype(int)
            counts.update(map(tuple, opaque))
        self._fit_linkage(counts)
        return self

    def _fit_linkage(self, counts: Counter) -> None:
        """Agglomerative clustering cut at ``distance``; each cluster maps to
        its most frequent member color."""
        unique_colors = list(counts)
        if not unique_colors:
            return
        if len(unique_colors) == 1:  # scipy linkage needs >= 2 observations
            color = unique_colors[0]
            self.representatives.append(color)
            self._mapping[color] = color
            return
        if len(unique_colors) > self.max_colors:
            unique_colors = sorted(counts, key=lambda c: (counts[c], c), reverse=True)[
                : self.max_colors
            ]
        merge_tree = hierarchy.linkage(
            np.array(unique_colors, dtype=float),
            method=self.linkage,
            metric="euclidean",
        )
        labels = hierarchy.fcluster(merge_tree, t=self.distance, criterion="distance")
        clusters: dict[int, list[RGB]] = {}
        for color, label in zip(unique_colors, labels, strict=True):
            clusters.setdefault(int(label), []).append(color)
        for label in sorted(clusters):
            members = clusters[label]
            # Tie-break equal counts by color tuple so video mappings are
            # reproducible across runs.
            rep = max(members, key=lambda c: (counts[c], c))
            self.representatives.append(rep)
            for color in members:
                self._mapping[color] = rep

    def apply(self, image: Image.Image) -> Image.Image:
        """Remap an image's opaque colors through the fitted mapping. Colors
        unseen at fit time map to the nearest representative within the
        distance, else pass through unchanged. Transparent pixels are kept."""
        rgba = np.asarray(as_rgba(image)).copy()
        height, width = rgba.shape[:2]
        pixels = rgba.reshape(-1, 4)
        opaque = pixels[:, 3] >= self.alpha_threshold
        unique, inverse = np.unique(
            pixels[opaque, :3].astype(int), axis=0, return_inverse=True
        )
        remapped = np.empty_like(unique)
        unseen_indices = []
        for i, color in enumerate(map(tuple, unique)):
            mapped = self._mapping.get(color)
            if mapped is None:
                unseen_indices.append(i)
            else:
                remapped[i] = mapped
        if unseen_indices:
            unseen = unique[unseen_indices]
            resolved = self._nearest_representatives(unseen)
            remapped[unseen_indices] = resolved
            # Keep at most one extra palette of cached lookups. Long videos
            # can introduce new colors on every frame. Recomputing a miss
            # gives the same answer because the representatives are fixed.
            room = 2 * self.max_colors - len(self._mapping)
            if room > 0:
                self._mapping.update(
                    zip(
                        map(tuple, unseen[:room]),
                        map(tuple, resolved[:room]),
                        strict=True,
                    )
                )
        pixels[opaque, :3] = remapped[inverse]
        return Image.fromarray(pixels.reshape(height, width, 4), mode="RGBA")


def merge_output_colors(
    image: Image.Image,
    dominant: DominantConfig | None = None,
    alpha_threshold: int | None = None,
) -> Image.Image:
    """Fit-and-apply :class:`ColorMerger` convenience for a single image."""
    merger = ColorMerger(dominant, alpha_threshold=alpha_threshold)
    return merger.fit([image]).apply(image)


def palette_img(
    image: Image.Image,
    color_config: ColorConfig | None = None,
    intermediate_dir: Path | None = None,
    *,
    background_hex: str | None = None,
) -> Image.Image:
    """
    Quantize the image to at most ``color_config.palette.num_colors`` and
    return the paletted image.
    Saves the quantized image to intermediate_dir if it is not None.

    The default MAXCOVERAGE method gives the best results overall, though some
    images need a large num_colors even when they have few actual colors; for
    those, Quantize.FASTOCTREE can work better. If the colors look wrong, try
    increasing num_colors.
    """
    color_config = color_config or ColorConfig()
    image_rgb = clamp_alpha(
        image, color_config, mode="RGB", background_hex=background_hex
    )
    palette = color_config.palette
    quantized_img = image_rgb.quantize(
        colors=palette.num_colors,
        method=palette.quantize,
        dither=palette.dither_mode,
        kmeans=palette.kmeans,
    )
    if intermediate_dir is not None:
        quantized_img.save(intermediate_dir / "quantized_original.png")
    return quantized_img


def boundary_counts(image: Image.Image) -> Counter[RGB | None]:
    """Count each border pixel once. None represents existing transparency."""
    rgba = np.asarray(as_rgba(image))
    if min(image.size) == 1:
        boundary = rgba.reshape(-1, 4)
    else:
        boundary = np.concatenate((rgba[0], rgba[-1], rgba[1:-1, 0], rgba[1:-1, -1]))
    return Counter((int(r), int(g), int(b)) if a else None for r, g, b, a in boundary)


def most_common_boundary_color(image: Image.Image) -> RGB | None:
    """Return None when the background is already transparent."""
    return boundary_counts(image).most_common(1)[0][0]


def apply_background_transparency(
    image: Image.Image, background_color: RGB
) -> Image.Image:
    """
    Set alpha=0 for ALL pixels matching ``background_color`` (no flood fill).

    Takes the background color explicitly so callers processing many related
    images (video frames) can decide it once and apply it consistently.
    """
    rgba = np.array(as_rgba(image))
    matches = (rgba[..., :3] == np.array(background_color, dtype=np.uint8)).all(axis=-1)
    rgba[matches, 3] = 0
    return Image.fromarray(rgba, mode="RGBA")


def make_background_transparent(image: Image.Image) -> Image.Image:
    """
    Make the background fully transparent by:
      1) Identifying the most common color on the image boundary
      2) Setting alpha=0 for all pixels matching that color

    Note: This sets transparency for ALL pixels matching the boundary color,
    not just boundary pixels (no flood fill).
    """
    background = most_common_boundary_color(image)
    return (
        image
        if background is None
        else apply_background_transparency(image, background)
    )
