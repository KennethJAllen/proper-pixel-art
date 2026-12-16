"""Run each performance probe in a fresh process. Linux and macOS only."""

import argparse
import json
import resource
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter


def measure(case):
    import numpy as np
    from PIL import Image

    from proper_pixel_art import pixelate, pixelate_video

    rng = np.random.default_rng(42)
    size = 512 if case == "video" else int(case)
    source = Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8))
    image = source.resize((size, size), Image.Resampling.NEAREST)
    with tempfile.TemporaryDirectory() as directory:
        if case == "video":
            path = Path(directory) / "sample.gif"
            frames = [
                Image.fromarray(np.roll(np.asarray(image), 8 * i, axis=1))
                for i in range(12)
            ]
            frames[0].save(path, save_all=True, append_images=frames[1:], duration=50)
            del frames
            start = perf_counter()
            pixelate_video(path, path.with_suffix(".mp4"))
        else:
            start = perf_counter()
            pixelate(image)
        elapsed = perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        case=case,
        seconds=elapsed,
        peak_mib=peak / (1024**2 if sys.platform == "darwin" else 1024),
        fps=12 / elapsed if case == "video" else None,
    )


if __name__ == "__main__":
    cases = ["512", "1024", "2048", "video"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=cases)
    args = parser.parse_args()
    if args.case:
        print(json.dumps(measure(args.case)))
    else:
        for case in cases:
            subprocess.run([sys.executable, __file__, "--case", case], check=True)
