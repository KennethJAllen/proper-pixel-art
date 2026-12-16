"""Sequential frame I/O for videos and GIFs.

GIFs are decoded with Pillow so that frame disposal, partial (offset) frames,
per-frame durations, and transparency are handled correctly: every yielded
frame is a full logical-screen RGBA image. Other formats (mp4, ...) are decoded
with OpenCV using sequential reads only — random seeks via
``CAP_PROP_POS_FRAMES`` are slow and unreliable for some codecs.
"""

import logging
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageSequence

from proper_pixel_art.config import ColorConfig

logger = logging.getLogger(__name__)

_MAX_PALETTE_MOSAIC_PIXELS = 2_000_000
DEFAULT_FPS = 24.0
DEFAULT_GIF_DURATION_MS = 100


@dataclass
class VideoInfo:
    """Basic metadata about a video/GIF file."""

    n_frames: int  # exact for GIF; a codec estimate for other formats
    fps: float  # average rate for GIFs with variable frame durations
    size: tuple[int, int]  # (width, height)
    exact_count: bool
    has_frame_delays: bool = False

    def __post_init__(self) -> None:
        if min(self.size) <= 0:
            raise ValueError(f"Invalid video dimensions {self.size}")

    def check_frame(self, frame: Image.Image) -> None:
        if frame.size != self.size:
            raise ValueError(f"Expected video frame size {self.size}, got {frame.size}")


def _is_gif(path: Path) -> bool:
    if path.suffix.lower() == ".gif":
        return True
    try:
        with Image.open(path) as img:
            return img.format == "GIF"
    except OSError:
        return False


def _frame_duration_ms(frame: Image.Image) -> int:
    duration = frame.info.get("duration", DEFAULT_GIF_DURATION_MS)
    # Some GIFs declare a 0ms delay; browsers clamp those to a sane default.
    return int(duration) if duration else DEFAULT_GIF_DURATION_MS


def probe(path: Path) -> VideoInfo:
    """Read metadata for a video/GIF without keeping frames in memory."""
    path = Path(path)
    if _is_gif(path):
        durations = [d for _, d in _iter_gif_durations(path)]
        if not durations:
            raise ValueError(f"Could not read any frames from {path}")
        with Image.open(path) as img:
            size = img.size
        fps = 1000.0 / (sum(durations) / len(durations))
        return VideoInfo(
            n_frames=len(durations),
            fps=fps,
            size=size,
            exact_count=True,
            has_frame_delays=True,
        )

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Could not open video file {path}")
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        size = (
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
    finally:
        cap.release()
    return VideoInfo(
        n_frames=n_frames,
        fps=fps if fps > 0 else DEFAULT_FPS,
        size=size,
        exact_count=False,
    )


def _iter_gif_durations(path: Path) -> Iterator[tuple[int, int]]:
    """Yield (frame_index, duration_ms) without converting frames to RGBA."""
    with Image.open(path) as img:
        for index, frame in enumerate(ImageSequence.Iterator(img)):
            yield index, _frame_duration_ms(frame)


def _iter_gif_frames(path: Path) -> Iterator[tuple[Image.Image, int]]:
    with Image.open(path) as img:
        for frame in ImageSequence.Iterator(img):
            # Pillow composites disposal/offset semantics when seeking, so the
            # converted frame is always the full logical-screen size.
            yield frame.convert("RGBA"), _frame_duration_ms(frame)


def _iter_cv2_frames(path: Path) -> Iterator[tuple[Image.Image, int]]:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Could not open video file {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration_ms = int(round(1000.0 / (fps if fps > 0 else DEFAULT_FPS)))
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            yield Image.fromarray(rgb).convert("RGBA"), duration_ms
    finally:
        cap.release()


def iter_frames(path: Path) -> Iterator[tuple[Image.Image, int]]:
    """Yield (full-size RGBA frame, duration_ms) for every frame, in order."""
    path = Path(path)
    if _is_gif(path):
        yield from _iter_gif_frames(path)
    else:
        yield from _iter_cv2_frames(path)


def read_sample_frames(
    path: Path, num_samples: int, info: VideoInfo | None = None
) -> list[Image.Image]:
    """Sample evenly, repeating the pass if the advertised frame count is wrong.

    An extra sequential decode keeps memory bounded even for unindexed inputs.
    """
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")
    info = info or probe(path)
    count = max(0, info.n_frames)
    for _ in range(2):
        targets = set(np.linspace(0, count - 1, min(count, num_samples), dtype=int))
        samples = []
        decoded = 0
        for decoded, (frame, _) in enumerate(iter_frames(path), start=1):
            info.check_frame(frame)
            if decoded - 1 in targets:
                samples.append(frame)
        if decoded == 0:
            raise ValueError(f"Could not read any frames from {path}")
        if decoded == count:
            return samples
        count = decoded
    raise ValueError(f"Frame count changed while reading {path}")


def gif_delays(frame_count: int, fps: float) -> list[int]:
    """Round cumulative timestamps to GIF ticks, preserving elapsed time."""
    ticks = [round(i * 100 / fps) for i in range(frame_count + 1)]
    return [10 * max(1, b - a) for a, b in zip(ticks, ticks[1:], strict=False)]


def write_mp4(
    frames_iter: Iterable[Image.Image],
    output_path: Path,
    fps: float,
    frame_size: tuple[int, int],
) -> None:
    """Write frames to MP4, streaming one frame at a time.

    Encodes with libx264 at crf=1 (near-lossless) in yuv420p, the one pixel
    format every player (including Safari/QuickTime) accepts. The 4:2:0
    chroma subsampling is invisible for pixel art once each logical pixel
    spans at least a 2x2 block, and crf=1 preserves the hard edges that
    default rate control smears.
    """
    import av  # lazy: only MP4 writing needs it

    width, height = frame_size
    # yuv420p requires even dimensions; pad right/bottom by replicating the
    # edge row/column (visually invisible for pixel art).
    out_w, out_h = width + width % 2, height + height % 2

    logger.info("Writing MP4 (libx264, crf 1)")
    with av.open(str(output_path), mode="w") as container:
        stream = container.add_stream(
            "libx264", rate=Fraction(fps).limit_denominator(65535)
        )
        stream.width, stream.height = out_w, out_h
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "1", "preset": "medium"}
        for frame in frames_iter:
            rgb = np.asarray(frame.convert("RGB"))
            if (out_w, out_h) != (width, height):
                rgb = np.pad(
                    rgb, ((0, out_h - height), (0, out_w - width), (0, 0)), mode="edge"
                )
            video_frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            # Convert chroma with an exact 2x2 box filter ("AREA"): the
            # default bicubic filter's wide taps bleed chroma several pixels
            # across the hard color edges pixel art is made of.
            video_frame = video_frame.reformat(format="yuv420p", interpolation="AREA")
            for packet in stream.encode(video_frame):
                container.mux(packet)
        for packet in stream.encode():  # flush
            container.mux(packet)


def write_gif(
    frames: list[Image.Image],
    output_path: Path,
    durations_ms: list[int],
    color_config: ColorConfig | None = None,
) -> None:
    """Write frames to GIF with a single shared palette and per-frame durations.

    GIF transparency is binary: pixels with alpha below the configured
    threshold map to one reserved transparent palette index.
    """
    color_config = color_config or ColorConfig()
    alpha_arrays = [np.asarray(f.convert("RGBA"))[..., 3] for f in frames]
    has_transparency = any(
        (alpha < color_config.alpha_threshold).any() for alpha in alpha_arrays
    )

    # One palette for the whole animation: quantize a mosaic of all frames.
    # Reserve index 255 for transparency when needed.
    max_colors = 255 if has_transparency else 256
    rgb_frames = [f.convert("RGB") for f in frames]
    # Frames are nearest-neighbor upscaled true-resolution images, so every
    # color is duplicated scale_result**2 times; stride-subsampling large
    # mosaics bounds memory without meaningfully changing the palette.
    total_pixels = sum(f.width * f.height for f in rgb_frames)
    stride = max(1, round((total_pixels / _MAX_PALETTE_MOSAIC_PIXELS) ** 0.5))
    mosaic_array = np.concatenate(
        [np.asarray(f)[::stride, ::stride] for f in rgb_frames], axis=0
    )
    global_palette = Image.fromarray(mosaic_array, mode="RGB").quantize(
        colors=max_colors,
        method=color_config.palette.quantize,
        dither=Image.Dither.NONE,
    )
    palette_data = global_palette.getpalette()
    palette_data = palette_data + [0] * (768 - len(palette_data))

    p_frames = []
    for rgb, alpha in zip(rgb_frames, alpha_arrays, strict=True):
        p_frame = rgb.quantize(palette=global_palette, dither=Image.Dither.NONE)
        if has_transparency:
            indices = np.asarray(p_frame).copy()
            indices[alpha < color_config.alpha_threshold] = 255
            p_frame = Image.fromarray(indices, mode="P")
        p_frame.putpalette(palette_data)
        p_frames.append(p_frame)

    save_kwargs = {}
    if has_transparency:
        save_kwargs.update(transparency=255, disposal=2)
    p_frames[0].save(
        output_path,
        save_all=True,
        append_images=p_frames[1:],
        duration=durations_ms,
        loop=0,
        optimize=False,
        # Passing the shared palette makes Pillow write one global color
        # table instead of a local table on every delta frame.
        palette=bytes(palette_data),
        **save_kwargs,
    )
