"""Run a revision in isolation, reusing the same cases and metrics."""

import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from tests.cases import PIXELATE_PNG_CASES
from tests.reconstruction import pixel_metrics
from tests.synthetic_mesh import evaluate_mesh, expected_mesh

from .datasets import EXTERNAL, external, load_external, local_cases


def measure(case, root, cache_dir, artifacts=None, config=None):
    from proper_pixel_art import PixelateConfig, pixelate
    from proper_pixel_art.utils import overlay_mesh_lines, scale_img

    image, target, info = (
        load_external(case, root, cache_dir)
        if case.suite in EXTERNAL
        else local_cases()[case]
    )
    if case.suite == "examples" and not config:
        config = {**PIXELATE_PNG_CASES[case.key]["config"], "scale_result": 1}
    settings = PixelateConfig.from_dict(config or {})
    diagnostics = {}
    kwargs = {}
    if artifacts:
        import inspect

        if "diagnostics" in inspect.signature(pixelate).parameters:
            kwargs["diagnostics"] = diagnostics
    start = time.perf_counter()
    result = pixelate(image, settings, **kwargs)
    scale = result.upscale_factor
    row = dict(
        **asdict(case),
        seconds=time.perf_counter() - start,
        size=result.image.size,
        width=result.pixel_width / scale,
    )
    expected = None
    if case.suite in EXTERNAL:
        run, _ = external(root)
        bg, u, v = info
        scores = run.S.score(
            np.asarray(target), np.asarray(result.image), bg, u, v, True
        )
        scores.pop("grid_align")
        row.update(scores)
        # Compare actual cuts to the source coordinate maps on the two centerlines.
        expected = []
        for axis, coords in zip(result.mesh, (u, v), strict=True):
            cuts = np.flatnonzero(np.diff(np.floor(coords))) + 1
            expected.append((np.r_[0, cuts, len(coords)] * scale).tolist())
            actual = np.asarray(axis[1:-1]) / scale
            row.setdefault("boundary_f1", []).append(boundary_f1(cuts, actual))
    elif case.suite in ("mesh", "reconstruction"):
        if case.suite == "mesh":
            width, offset = info
            expected = expected_mesh(image.size, width, scale, offset)
            row["width_passed"] = row["width"] == width
        else:
            expected = [(np.cumsum([0, *gaps]) * scale).tolist() for gaps in info]
        geometry = evaluate_mesh(result.mesh, expected, scale)
        row.update(
            exact=geometry["dimensions_passed"],
            boundaries=geometry["boundaries_passed"],
        )
    if target:
        row.update(pixel_metrics(target, result.image))
    if artifacts:
        artifacts.mkdir(parents=True, exist_ok=True)
        image.save(artifacts / "input.png")
        if target:
            target.save(artifacts / "target.png")
        result.image.save(artifacts / "result.png")
        overlay_mesh_lines(scale_img(image, scale), result.mesh).save(
            artifacts / "mesh.png"
        )
        if expected:
            diagnostics["geometry"] = evaluate_mesh(result.mesh, expected, scale)
        (artifacts / "diagnostics.json").write_text(
            json.dumps(
                dict(mesh=result.mesh, scale=scale, **diagnostics),
                default=lambda x: x.tolist(),
            )
        )
    return row


def boundary_f1(expected, actual):
    """Maximum ordered one-to-one matches within half a source pixel."""
    i = j = matches = 0
    while i < len(expected) and j < len(actual):
        if abs(expected[i] - actual[j]) <= 0.5:
            matches += 1
            i += 1
            j += 1
        elif expected[i] < actual[j]:
            i += 1
        else:
            j += 1
    total = len(expected) + len(actual)
    return 2 * matches / total if total else 1.0


def run(cases, root, cache_dir, path, workers, config=None):
    from functools import partial

    work = partial(measure, root=root, cache_dir=cache_dir, config=config)
    done = {}
    if path.exists():
        with path.open() as f:
            done = {(r["suite"], r["key"]): r for r in map(json.loads, f)}
    todo = [case for case in cases if (case.suite, case.key) not in done]
    if todo:
        with (
            ProcessPoolExecutor(
                workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=cv2.setNumThreads,
                initargs=(1,),
            ) as pool,
            path.open("a") as sink,
        ):
            for n, row in enumerate(pool.map(work, todo), 1):
                print(json.dumps(row), file=sink, flush=True)
                done[row["suite"], row["key"]] = row
                if n % 100 == 0:
                    print(n, len(todo), flush=True)
    return [done[c.suite, c.key] for c in cases]


if __name__ == "__main__":
    import sys

    from .datasets import Case

    path = Path(sys.argv[1])
    job = json.loads(path.read_text())
    cases = [Case(**item) for item in job["cases"]]
    root = Path(job["root"]) if job["root"] else None
    data = Path(job["data"])
    if job["artifacts"]:
        rows = [
            measure(c, root, data, Path(job["artifacts"]) / c.suite / c.key)
            for c in cases
        ]
    else:
        rows = run(cases, root, data, Path(job["cache"]), job["workers"], job["config"])
    path.write_text(json.dumps(rows))
