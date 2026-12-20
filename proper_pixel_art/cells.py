"""Half-open cell assignment and per-cell color aggregation."""

from dataclasses import dataclass

import numpy as np
from PIL import Image

from proper_pixel_art.config import ColorConfig
from proper_pixel_art.utils import Mesh, as_rgba


@dataclass
class CellMap:
    """Precomputed per-pixel cell assignment for a fixed mesh and image size.

    Each sample can optionally represent several scaled pixels.
    """

    cell_id: np.ndarray  # (H, W) integer; -1 marks pixels outside the mesh bounds
    n_cells: int  # n_rows * n_cols
    out_shape: tuple[int, int]  # (n_rows, n_cols) of the downsampled image
    cell_sizes: np.ndarray  # (n_cells,) pixel count per cell
    weights: np.ndarray | None = None  # scaled pixel area per sample


def build_cell_map(mesh_lines: Mesh, image_hw: tuple[int, int]) -> CellMap:
    """
    Map every pixel of an ``image_hw``-sized image to its mesh cell index.

    Cell (j, i) covers pixels with x in [lines_x[i], lines_x[i+1]) and
    y in [lines_y[j], lines_y[j+1]); pixels outside [lines[0], lines[-1])
    get cell_id -1.
    """
    lines_x, lines_y = mesh_lines
    height, width = image_hw
    lx = np.asarray(lines_x, dtype=np.int64)
    ly = np.asarray(lines_y, dtype=np.int64)
    n_cols, n_rows = len(lines_x) - 1, len(lines_y) - 1

    coords_x = np.arange(width)
    coords_y = np.arange(height)
    xs = (np.searchsorted(lx, coords_x, side="right") - 1).astype(np.int32)
    ys = (np.searchsorted(ly, coords_y, side="right") - 1).astype(np.int32)
    xs[(coords_x < lx[0]) | (coords_x >= lx[-1])] = -1
    ys[(coords_y < ly[0]) | (coords_y >= ly[-1])] = -1

    cell_id = ys[:, None] * n_cols + xs[None, :]
    cell_id[(ys[:, None] < 0) | (xs[None, :] < 0)] = -1

    n_cells = n_rows * n_cols
    cell_sizes = np.bincount(cell_id[cell_id >= 0], minlength=n_cells)
    return CellMap(
        cell_id=cell_id,
        n_cells=n_cells,
        out_shape=(n_rows, n_cols),
        cell_sizes=cell_sizes,
    )


# Target number of (source pixel, cell) intersections per batch. A single
# complete mesh row can exceed it, but its cells never straddle two batches.
_BATCH_SAMPLES = 128 * 1024


@dataclass
class _Axis:
    source: np.ndarray
    cell: np.ndarray
    weights: np.ndarray
    boundaries: np.ndarray

    @classmethod
    def build(cls, lines: list[int], size: int, scale: int) -> "_Axis":
        """Split source pixels only where a mesh boundary crosses them."""
        lines = np.clip(lines, 0, size * scale)
        cuts = np.union1d(lines, np.arange(0, size * scale, scale))
        cuts = cuts[(cuts >= lines[0]) & (cuts <= lines[-1])]
        return cls(
            source=cuts[:-1] // scale,
            cell=np.searchsorted(lines, cuts[:-1], side="right") - 1,
            weights=np.diff(cuts),
            boundaries=np.searchsorted(cuts, lines),
        )


class CellSampler:
    """Sample native images against a scaled mesh, reusable across frames."""

    def __init__(self, mesh: Mesh, size: tuple[int, int], scale: int):
        self.x = _Axis.build(mesh[0], size[0], scale)
        self.y = _Axis.build(mesh[1], size[1], scale)
        self.shape = (len(mesh[1]) - 1, len(mesh[0]) - 1)

    def sample(
        self,
        pixels: np.ndarray,
        config: ColorConfig,
        *,
        palette: np.ndarray | None = None,
        alpha: np.ndarray | None = None,
    ) -> Image.Image:
        """Collapse RGBA samples or palette indices with original alpha."""
        x, y = self.x, self.y
        rows, cols = self.shape
        output = np.zeros((*self.shape, 4), dtype=np.uint8)
        first = 0
        while first < rows:
            start = y.boundaries[first]
            limit = start + _BATCH_SAMPLES // max(1, len(x.source))
            last = max(
                first + 1, int(y.boundaries.searchsorted(limit, side="right")) - 1
            )
            band = slice(start, y.boundaries[last])
            ids = (y.cell[band, None] - first) * cols + x.cell
            # The integer area is exactly the multiplicity under nearest-neighbor
            # expansion, even for split pixels and clipped outer cells.
            weights = y.weights[band, None] * x.weights
            count = (last - first) * cols
            sizes = np.bincount(ids.ravel(), weights.ravel(), minlength=count)
            cells = CellMap(ids, count, (last - first, cols), sizes, weights)
            indices = (y.source[band, None], x.source)
            if palette is None:
                output[first:last] = downsample_binned(pixels[indices], cells, config)
            else:
                output[first:last] = downsample_quantized(
                    pixels[indices],
                    alpha[indices] if alpha is not None else None,
                    cells,
                    palette,
                    config,
                )
            first = last
        return Image.fromarray(output)


def _votes(
    cells: CellMap, alpha: np.ndarray | None, config: ColorConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the visible sample mask, IDs, weights and per-cell opaque area."""
    valid = cells.cell_id >= 0
    if alpha is not None:
        valid &= alpha >= config.alpha_threshold
    ids = cells.cell_id[valid].astype(np.int64, copy=False)
    weights = (
        cells.weights[valid]
        if cells.weights is not None
        else np.ones(len(ids), dtype=np.int64)
    )
    counts = np.bincount(ids, weights, minlength=cells.n_cells)
    opaque = counts > (
        cells.cell_sizes * (1 - config.transparency_majority_fraction)
        if alpha is not None
        else 0
    )
    return valid, ids, weights, np.where(opaque, counts, 0)


def _modes(
    ids: np.ndarray,
    values: np.ndarray,
    weights: np.ndarray,
    n_cells: int,
    n_bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted mode and count per cell. Ties go to the lowest bin."""
    keys = ids * n_bins + values
    # Use a dense histogram for ordinary palettes and bin sizes. Small bins
    # can span 256**3 colors, so group only occupied keys in that case.
    if n_cells * n_bins <= 1_000_000:
        counts = np.bincount(keys, weights, minlength=n_cells * n_bins).reshape(
            n_cells, n_bins
        )
        mode = counts.argmax(axis=1)
        return mode, counts[np.arange(n_cells), mode]
    unique, inverse = np.unique(keys, return_inverse=True)
    counts = np.bincount(inverse, weights)
    cells, bins = np.divmod(unique, n_bins)
    maxima = np.zeros(n_cells, dtype=counts.dtype)
    np.maximum.at(maxima, cells, counts)
    winners = counts == maxima[cells]
    mode = np.full(n_cells, n_bins, dtype=np.int64)
    np.minimum.at(mode, cells[winners], bins[winners])
    return mode, maxima


def downsample_quantized(
    palette_idx: np.ndarray,
    alpha: np.ndarray | None,
    cell_map: CellMap,
    palette_rgb: np.ndarray,
    color_config: ColorConfig,
) -> np.ndarray:
    """Per-cell palette mode. Transparent pixels never vote."""
    valid, ids, weights, opaque = _votes(cell_map, alpha, color_config)
    mode, _ = _modes(
        ids, palette_idx[valid], weights, cell_map.n_cells, len(palette_rgb)
    )
    visible = opaque > 0
    out = np.zeros((cell_map.n_cells, 4), dtype=np.uint8)
    out[visible, :3] = palette_rgb[mode[visible]]
    out[visible, 3] = 255
    return out.reshape(*cell_map.out_shape, 4)


def downsample_binned(
    rgba: np.ndarray,
    cell_map: CellMap,
    color_config: ColorConfig,
) -> np.ndarray:
    """Select the winning offset bin, then its weighted per-channel median."""
    valid, ids, weights, opaque = _votes(cell_map, rgba[..., 3], color_config)
    n = cell_map.n_cells
    out = np.zeros((n, 4), dtype=np.uint8)
    visible = opaque > 0
    if not visible.any():
        return out.reshape(*cell_map.out_shape, 4)
    rgb = rgba[valid, :3]
    size = min(color_config.dominant.bin_size, 256)
    bins = 255 // size + 1

    def winning_bin(offset: int) -> tuple[np.ndarray, np.ndarray]:
        # Widen before adding the offset or packing the three channel indices.
        coords = np.minimum(rgb.astype(np.int32) + offset, 255) // size
        values = (coords[:, 0] * bins + coords[:, 1]) * bins + coords[:, 2]
        mode, counts = _modes(ids, values, weights, n, bins**3)
        return values == mode[ids], counts

    standard, count = winning_bin(0)
    shifted, shifted_count = winning_bin(size // 2)
    chosen = np.where((count >= shifted_count)[ids], standard, shifted)
    # The original small-cell rule counts scaled pixels, not source samples.
    keep = (opaque[ids] > 0) & ((opaque[ids] <= 3) | chosen)
    ids, rgb, weights = ids[keep], rgb[keep], weights[keep]
    out[visible, 3] = 255

    # Sort by cell then channel value. Cumulative areas locate both middle
    # pixels without physically repeating any samples.
    sizes = np.bincount(ids, weights, minlength=n)[visible].astype(np.int64)
    starts = np.cumsum(sizes) - sizes
    lo = starts + (sizes - 1) // 2
    hi = starts + sizes // 2
    for channel in range(3):
        values = rgb[:, channel]
        order = np.argsort(ids * 256 + values)
        ends = np.cumsum(weights[order])
        lower = values[order[ends.searchsorted(lo, side="right")]].astype(np.uint16)
        upper = values[order[ends.searchsorted(hi, side="right")]]
        out[visible, channel] = (lower + upper) // 2
    return out.reshape(*cell_map.out_shape, 4)


def downsample(
    image: Image.Image,
    mesh_lines: Mesh,
    skip_quantization: bool | None = None,
    original_alpha: np.ndarray | None = None,
    color_config: ColorConfig | None = None,
    cell_map: CellMap | None = None,
) -> Image.Image:
    """
    Collapse each mesh cell to a single representative color, returning one
    output pixel per cell as an RGBA image.

    The palette path expects P or RGB pixels and an optional original alpha
    channel. The dominant path reads RGBA directly. Explicit skip_quantization
    is supported for callers of the original helper.
    """
    color_config = color_config or ColorConfig(method="palette")
    method = color_config.method
    if skip_quantization is not None:
        method = "dominant" if skip_quantization else "palette"
    if cell_map is None:
        cell_map = build_cell_map(mesh_lines, (image.height, image.width))

    if method == "dominant":
        rgba = np.asarray(as_rgba(image))
        out = downsample_binned(rgba, cell_map, color_config)
    else:
        if image.mode == "P":
            palette_rgb = np.array(image.getpalette(), dtype=np.uint8).reshape(-1, 3)
            palette_idx = np.asarray(image)
        else:
            arr = np.asarray(image.convert("RGB"))
            palette_rgb, inverse = np.unique(
                arr.reshape(-1, 3), axis=0, return_inverse=True
            )
            palette_idx = inverse.reshape(arr.shape[:2])
        out = downsample_quantized(
            palette_idx, original_alpha, cell_map, palette_rgb, color_config
        )

    return Image.fromarray(out, mode="RGBA")
