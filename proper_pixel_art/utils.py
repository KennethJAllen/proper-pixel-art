"""Utility functions"""

from pathlib import Path

from PIL import Image, ImageDraw

Lines = list[int]  # Lines are a list of pixel indices for an image
Mesh = tuple[
    Lines, Lines
]  # A mesh is a tuple of lists of x coordinates and y coordinates for lines


def build_output_path(
    out_path: Path, input_path: Path, stem_suffix: str = "", ext: str = "png"
) -> Path:
    """Resolve a directory output path to a default file name.

    A path with a suffix is treated as an explicit file path and returned
    unchanged; a directory gets ``{input stem}{stem_suffix}.{ext}``.
    """
    if out_path.suffix:
        return out_path
    return out_path / f"{input_path.stem}{stem_suffix}.{ext}"


def overlay_mesh_lines(
    image: Image.Image,
    mesh: Mesh,
    line_color: tuple[int, int, int] = (255, 0, 0),
    line_width: int = 1,
) -> Image.Image:
    """
    Overlay mesh which includes vertical (lines_x) and horizontal (lines_y) grid lines
    over image for visualization.
    """
    canvas = image.convert("RGBA")
    draw = ImageDraw.Draw(canvas)

    lines_x, lines_y = mesh

    w, h = canvas.size
    for x in lines_x:
        x = min(x, w - 1)
        draw.line([(x, 0), (x, h)], fill=(*line_color, 255), width=line_width)

    for y in lines_y:
        y = min(y, h - 1)
        draw.line([(0, y), (w, y)], fill=(*line_color, 255), width=line_width)

    return canvas


def as_rgba(image: Image.Image) -> Image.Image:
    """Avoid a copy when an RGBA input can be reused without mutation."""
    return image if image.mode == "RGBA" else image.convert("RGBA")


def scale_img(img: Image.Image, scale: int) -> Image.Image:
    """Scales the image up via nearest neighbor by scale factor."""
    if scale == 1:
        return img
    w, h = img.size
    w_new, h_new = int(w * scale), int(h * scale)
    new_size = w_new, h_new
    scaled_img = img.resize(new_size, resample=Image.Resampling.NEAREST)
    return scaled_img
