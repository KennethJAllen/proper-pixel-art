"""Deterministic case selection and loading. External artwork stays in its checkout."""

import json
import random
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from functools import cache

import numpy as np
from PIL import Image

from tests.cases import PIXELATE_PNG_CASES
from tests.reconstruction import cases
from tests.synthetic_mesh import synthetic_cases

XPRITE = "30416c2a9806c2a6a83e4cdfcf05ac466a08c66f"
PIXELBENCH = "779cfc2548ac0da5957514e76d77d8f878ecb513"
LOCAL = ("mesh", "reconstruction", "examples")
EXTERNAL = ("ai", "v1")


@dataclass(frozen=True)
class Case:
    suite: str
    key: str
    category: str
    size_bin: str = ""
    holdout: bool = False


@cache
def local_cases():
    data = {}
    for key, family, width, image, offset in synthetic_cases():
        data[Case("mesh", key, family)] = (image, None, (width, offset))
    for key, target, image, _, xs, ys in cases():
        data[Case("reconstruction", key, key.split("-")[0])] = (image, target, (xs, ys))
    for key, example in PIXELATE_PNG_CASES.items():
        with Image.open(example["path"]) as image:
            data[Case("examples", key, "visual")] = (image.convert("RGBA"), None, None)
    return data


def check_revision(path, revision):
    def git(*args):
        return subprocess.check_output(["git", "-C", path, *args], text=True).strip()

    if (
        not path.is_dir()
        or git("rev-parse", "HEAD") != revision
        or git("status", "--porcelain", "-uno")
    ):
        raise ValueError(f"Expected a clean checkout of {revision} at {path}")


@cache
def external(root):
    sys.path.insert(0, str(root / "bench/xbench"))
    import run

    return run, {item["id"]: item for item in run.corpus(None)}


def external_cases(root, suite):
    run, items = external(root)
    held_out = set(sorted({i["source"] for i in items.values()})[::5])
    with (run.RESULTS / suite / "xprite.jsonl").open() as f:
        for row in map(json.loads, f):
            yield Case(
                suite,
                row["key"],
                row["category"],
                row["size_bin"],
                items[row["id"]]["source"] in held_out,
            )


def select(rows, profile):
    """Stratify before filtering so a category run reproduces a profile subset."""
    rows = list(rows)
    if profile == "full":
        return rows
    if profile == "holdout":
        return [r for r in rows if r.holdout]
    random.Random(42).shuffle(rows)
    counts = Counter()
    for_smoke = profile == "smoke"
    chosen = []
    for row in rows:
        if row.holdout:
            continue
        group = row.suite, row.category, "" if for_smoke else row.size_bin
        counts[group] += 1
        if (
            row.suite in LOCAL
            and (not for_smoke or row.suite == "examples")
            or counts[group] == 1
        ):
            chosen.append(row)
    return chosen


def load_external(case, root, cache_dir):
    run, items = external(root)
    generate = run._ai_case if case.suite == "ai" else run._v1_case
    folder = cache_dir / case.suite
    source = items[case.key.rsplit("__", 1)[0]]
    meta = generate(source, case.category, folder)
    with np.load(folder / (case.key + ".npz")) as data:
        bg = data["bg"] if meta["background"] == "white" else None
        return (
            Image.fromarray(data["img"]),
            Image.fromarray(data["gt"]),
            (bg, data["u"], data["v"]),
        )
