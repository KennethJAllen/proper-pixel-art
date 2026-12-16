"""Video and GIF pixelation support.

Pixelates animations in two passes for temporal consistency and speed:

1. Sample a few evenly-spaced frames and make every global decision once:
   the pixel mesh (from aggregated edge maps), the color palette, and the
   background color for transparency.
2. Stream all frames through a :class:`FramePipeline` that applies those
   decisions. MP4 is streamed and GIF retains the output frames for its palette.
"""

import logging
from collections import Counter
from itertools import chain
from math import ceil
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from proper_pixel_art import colors, mesh, utils, video_io
from proper_pixel_art.cells import (
    build_cell_map,
    downsample_binned,
    downsample_quantized,
)
from proper_pixel_art.config import (
    ColorConfig,
    MeshConfig,
    PixelateConfig,
    VideoConfig,
)
from proper_pixel_art.utils import Mesh

logger = logging.getLogger(__name__)


def _scaled_greys(
    frames: list[Image.Image],
    upscale_factor: int,
    mesh_config: MeshConfig | None = None,
) -> list[np.ndarray]:
    """Prepare samples for edge voting and scoring at the same resolution."""
    return [
        mesh.compute_grey(
            utils.scale_img(utils.as_rgba(frame), upscale_factor),
            mesh_config=mesh_config,
        )
        for frame in frames
    ]


def aggregate_edge_maps(
    greys: list[np.ndarray],
    mesh_config: MeshConfig | None = None,
    min_vote_fraction: float | None = None,
) -> np.ndarray:
    """
    Compute per-frame edge maps and keep edges present in at least
    ``min_vote_fraction`` of the frames.

    Args:
        greys: Per-frame grayscale arrays from :func:`_scaled_greys` (all the
            same size)
        mesh_config: Tunable mesh-detection parameters (Canny, closing, ...)
        min_vote_fraction: Minimum fraction of frames an edge pixel must
            appear in to be kept (default: ``VideoConfig.min_vote_fraction``)

    Returns:
        Aggregated binary edge map (uint8, values 0 or 255)
    """
    if not greys:
        raise ValueError("Cannot aggregate edge maps without frames")
    mesh_config = mesh_config or MeshConfig()
    if min_vote_fraction is None:
        min_vote_fraction = VideoConfig().min_vote_fraction

    accumulator = None
    for grey in greys:
        _, edge_map = mesh.edges_from_grey(grey, mesh_config=mesh_config)
        if accumulator is None:
            accumulator = np.zeros(edge_map.shape, dtype=np.int32)
        accumulator += edge_map > 0

    min_votes = max(1, ceil(min_vote_fraction * len(greys)))
    return ((accumulator >= min_votes) * 255).astype(np.uint8)


def _edge_density_profiles(edge_map: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Column/row edge-density sums of a binary edge map, used as the 1-D
    evidence profiles for line snapping. There is no single grayscale source
    for the aggregated map, but edge density peaks at the same grid boundaries
    a gradient profile would."""
    binary = (edge_map > 0).astype(np.float64)
    return binary.sum(axis=0), binary.sum(axis=1)


def compute_video_mesh(
    frames: list[Image.Image],
    upscale_factor: int = 2,
    pixel_width: int | None = None,
    intermediate_dir: Path | None = None,
    mesh_config: MeshConfig | None = None,
    min_vote_fraction: float | None = None,
) -> tuple[Mesh, int]:
    """
    Compute a master mesh for a video from sampled frames.
    Falls back to upscale_factor=1 if the upscaled mesh is trivial.

    Args:
        frames: Sampled RGBA frames (all the same size)
        upscale_factor: Initial upscale factor for edge detection
        pixel_width: If set, skip automatic pixel width detection
        intermediate_dir: If set, save debug images
        mesh_config: Tunable mesh-detection parameters
        min_vote_fraction: See :func:`aggregate_edge_maps`

    Returns:
        Tuple of (mesh, upscale_factor used)
    """
    if not frames or any(frame.size != frames[0].size for frame in frames):
        raise ValueError("Mesh detection requires frames of the same size")

    def detect(scale: int, width: int | None) -> tuple[Mesh, int]:
        greys = _scaled_greys(frames, scale, mesh_config)
        aggregated = aggregate_edge_maps(
            greys, mesh_config=mesh_config, min_vote_fraction=min_vote_fraction
        )
        representative = (
            utils.scale_img(frames[0], scale) if intermediate_dir is not None else None
        )
        return mesh.compute_mesh_from_edges(
            aggregated,
            pixel_width=width,
            intermediate_dir=intermediate_dir,
            original_img=representative,
            mesh_config=mesh_config,
            profiles=_edge_density_profiles(aggregated),
            # Score within each frame so motion doesn't dilute the spatial variance.
            score_image=np.stack(greys) if width is None else None,
        )

    lines, factor, _ = mesh.with_scale_fallback(detect, upscale_factor, pixel_width)
    return lines, factor


def build_global_palette(
    frames: list[Image.Image],
    color_config: ColorConfig | None = None,
    intermediate_dir: Path | None = None,
) -> tuple[Image.Image, str]:
    """
    Build one shared palette from sampled frames so every frame quantizes to
    the same colors (no palette flicker between frames).

    Args:
        intermediate_dir: If set, save the quantized sample mosaic as a debug image.

    Returns:
        Tuple of (P-mode palette image, background hex used by clamp_alpha).
        The background hex must be reused when clamping each frame so
        transparent regions map to the same palette entry everywhere.
    """
    color_config = color_config or ColorConfig()
    mosaic_array = np.concatenate(
        [np.asarray(utils.as_rgba(frame)) for frame in frames], axis=0
    )
    mosaic = Image.fromarray(mosaic_array, mode="RGBA")

    common = colors.top_opaque_colors(mosaic, color_config)
    background = colors.pick_background(
        common, candidates=color_config.background_candidates
    )
    background_hex = "#{:02x}{:02x}{:02x}".format(*background)

    palette_img = colors.palette_img(
        mosaic, color_config, intermediate_dir, background_hex=background_hex
    )
    return palette_img, background_hex


class FramePipeline:
    """Applies precomputed global decisions (mesh, palette, background) to
    individual frames with vectorized per-frame work.

    The mesh was detected on frames upscaled by ``upscale_factor``; instead of
    resizing every frame, the constructor precomputes nearest-neighbor gather
    indices so per-frame data computed at the original resolution is expanded
    into the upscaled cell grid — identical cell statistics, no per-frame
    resize.
    """

    def __init__(
        self,
        mesh_lines: Mesh,
        upscale_factor: int,
        frame_size: tuple[int, int],
        sample_frames: list[Image.Image],
        transparent_background: bool = False,
        scale_result: int | None = None,
        color_config: ColorConfig | None = None,
        intermediate_dir: Path | None = None,
    ):
        width, height = frame_size
        factor = upscale_factor
        self.color_config = color_config or ColorConfig()
        self.scale_result = scale_result

        self.cell_map = build_cell_map(mesh_lines, (height * factor, width * factor))
        self._row_idx = np.arange(height * factor) // factor
        self._col_idx = np.arange(width * factor) // factor

        if self.color_config.method == "dominant":
            self.palette_img = None
            self.palette_rgb = None
            self.background_hex = None
        else:
            self.palette_img, self.background_hex = build_global_palette(
                sample_frames,
                color_config=self.color_config,
                intermediate_dir=intermediate_dir,
            )
            self.palette_rgb = np.array(
                self.palette_img.getpalette(), dtype=np.uint8
            ).reshape(-1, 3)

        # One merger fitted on the sample frames gives every frame the same
        # color mapping, so merging cannot flicker between frames.
        self.color_merger: colors.ColorMerger | None = None
        dominant = self.color_config.dominant
        merge = self.color_config.method == "dominant" and dominant.merge_distance > 0
        if merge or transparent_background:
            small_samples = [self._downsample_frame(f) for f in sample_frames]
        if merge:
            self.color_merger = colors.ColorMerger(
                dominant, alpha_threshold=self.color_config.alpha_threshold
            ).fit(small_samples)

        self.background_color: colors.RGB | None = None
        if transparent_background:
            self.background_color = self._pick_transparency_color(small_samples)

    def _upscaled(self, array: np.ndarray) -> np.ndarray:
        """Nearest-neighbor expand an original-resolution array to the
        upscaled grid the mesh was computed on."""
        return array[self._row_idx[:, None], self._col_idx]

    def _downsample_frame(self, frame: Image.Image) -> Image.Image:
        """Collapse one frame to true-resolution RGBA (no post-processing)."""
        frame_rgba = utils.as_rgba(frame)

        if self.color_config.method == "dominant":
            rgba = self._upscaled(np.asarray(frame_rgba))
            out = downsample_binned(rgba, self.cell_map, self.color_config)
        else:
            clamped = colors.clamp_alpha(
                frame_rgba,
                self.color_config,
                mode="RGB",
                background_hex=self.background_hex,
            )
            quantized = clamped.quantize(
                palette=self.palette_img,
                dither=self.color_config.palette.dither_mode,
            )
            palette_idx = self._upscaled(np.asarray(quantized))
            alpha = self._upscaled(np.asarray(frame_rgba.getchannel("A")))
            out = downsample_quantized(
                palette_idx, alpha, self.cell_map, self.palette_rgb, self.color_config
            )

        return Image.fromarray(out, mode="RGBA")

    def _pick_transparency_color(
        self, sample_frames: list[Image.Image]
    ) -> colors.RGB | None:
        """Most common boundary color across the downsampled sample frames,
        decided once so every frame clears the same background color."""
        boundary_counts: Counter = Counter()
        for small_img in sample_frames:
            # Match process(): the boundary color is picked on merged colors
            # because transparency is applied after merging there too.
            if self.color_merger is not None:
                small_img = self.color_merger.apply(small_img)
            boundary_counts.update(colors.boundary_counts(small_img))
        return boundary_counts.most_common(1)[0][0]

    def process(self, frame: Image.Image) -> Image.Image:
        """Pixelate a single frame using the precomputed global decisions."""
        result = self._downsample_frame(frame)

        if self.color_merger is not None:
            result = self.color_merger.apply(result)
        if self.background_color is not None:
            result = colors.apply_background_transparency(result, self.background_color)
        if self.scale_result and self.scale_result > 1:
            result = utils.scale_img(result, int(self.scale_result))
        return result


def pixelate_video(
    input_path: str | Path,
    output_path: str | Path | None = None,
    config: PixelateConfig | None = None,
    intermediate_dir: Path | None = None,
) -> Path:
    """
    Pixelate a video or GIF file.

    Samples a few frames to compute a master mesh and a global color palette,
    then applies both to every frame for a temporally consistent result.

    Args:
        input_path: Path to input video/GIF
        output_path: Path for the output file (directory or file). Defaults to
            the current directory; a directory gets the default
            ``{stem}_{W}x{H}.{ext}`` filename.
        config: A PixelateConfig bundling every tunable parameter, including
            the ``video`` section (output format, frames sampled for
            mesh/palette detection). Load one from YAML with
            PixelateConfig.from_yaml; defaults are used when omitted.
        intermediate_dir: Directory to save images visualizing intermediate steps

    Returns:
        Path to the output file

    The output format is taken from ``output_path``'s suffix when it has one
    (".mp4"/".gif"); otherwise from ``config.video.output_format`` (default
    "gif", regardless of the input format).
    """
    input_path = Path(input_path)
    output_path = Path(output_path) if output_path is not None else Path(".")
    cfg = config if config is not None else PixelateConfig()

    # Resolve output format: output suffix first, then the config.
    if output_path.suffix:
        output_format = output_path.suffix.lstrip(".").lower()
        if output_format not in ("mp4", "gif"):
            raise ValueError(
                f"Unsupported output format {output_format!r}: expected 'mp4' or "
                "'gif'. Use a .mp4/.gif output path or set video.output_format."
            )
    else:
        output_format = cfg.video.output_format

    # A directory output gets its default '{stem}_{W}x{H}.{ext}' filename once
    # the first processed frame reveals the output size.
    output_is_dir = not output_path.suffix

    if cfg.transparent_background and output_format == "gif":
        logger.warning(
            "GIF only supports binary transparency. "
            "Results may not look as expected with --transparent."
        )

    if cfg.transparent_background and output_format == "mp4":
        logger.warning(
            "MP4 output has no alpha channel. Use GIF to preserve transparency."
        )
    info = video_io.probe(input_path)

    # Pass 1: sample frames, then make all global decisions from them
    sample_frames = video_io.read_sample_frames(
        input_path, cfg.video.num_sample_frames, info
    )
    mesh_lines, upscale_factor = compute_video_mesh(
        sample_frames,
        upscale_factor=cfg.initial_upscale_factor,
        pixel_width=cfg.pixel_width,
        intermediate_dir=intermediate_dir,
        mesh_config=cfg.mesh,
        min_vote_fraction=cfg.video.min_vote_fraction,
    )
    pipeline = FramePipeline(
        mesh_lines,
        upscale_factor,
        info.size,
        sample_frames,
        transparent_background=cfg.transparent_background,
        scale_result=cfg.scale_result,
        color_config=cfg.colors,
        intermediate_dir=intermediate_dir,
    )

    # Pass 2: stream every frame through the pipeline. tqdm renders the CLI
    # progress bar; under 'ppa web', gr.Progress(track_tqdm=True) hooks the same
    # loop to drive the browser progress bar.
    total = info.n_frames if info.n_frames > 0 else None
    durations: list[int] = []
    seen_delays: set[int] = set()

    def processed_frames():
        for frame, duration in tqdm(
            video_io.iter_frames(input_path),
            total=total,
            desc="Processing frames",
            unit="frame",
        ):
            info.check_frame(frame)
            if info.has_frame_delays:
                if output_format == "gif":
                    durations.append(duration)
                else:
                    seen_delays.add(duration)
            yield pipeline.process(frame)

    if output_format == "gif":
        frames = list(processed_frames())
        if not frames:
            raise ValueError(f"Could not read any frames from {input_path}")
        if output_is_dir:
            width, height = frames[0].size
            output_path = utils.build_output_path(
                output_path, input_path, f"_{width}x{height}", output_format
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not info.has_frame_delays:
            durations = video_io.gif_delays(len(frames), info.fps)
        video_io.write_gif(frames, output_path, durations, color_config=cfg.colors)
    else:
        frames_iter = processed_frames()
        try:
            first = next(frames_iter)
        except StopIteration:
            raise ValueError(f"Could not read any frames from {input_path}") from None

        if output_is_dir:
            output_path = utils.build_output_path(
                output_path, input_path, f"_{first.width}x{first.height}", output_format
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        video_io.write_mp4(
            chain([first], frames_iter),
            output_path,
            info.fps,
            (first.width, first.height),
        )
        if seen_delays and max(seen_delays) > 1.1 * min(seen_delays):
            logger.warning(
                "Input has variable frame durations; "
                "MP4 output uses a constant frame rate."
            )

    logger.info("Saved pixelated video to %s", output_path)
    return output_path
