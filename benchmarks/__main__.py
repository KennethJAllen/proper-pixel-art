"""Compare grid recovery without switching branches. See benchmarks/README.md."""

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import yaml

from . import datasets, report
from .datasets import EXTERNAL, LOCAL, PIXELBENCH, XPRITE

ROOT = Path(__file__).resolve().parents[1]
BASE = "60a478921636f7d8bf5d5caa3f15ebb3ddd58b80"


def git(*args):
    return subprocess.check_output(["git", "-C", ROOT, *args])


def fingerprint(paths):
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def revision(ref):
    if ref == "working":
        return fingerprint((ROOT / "proper_pixel_art").rglob("*.py"))
    return (
        git("rev-parse", "--verify", "--end-of-options", ref + "^{commit}")
        .decode()
        .strip()
    )


def results(args, cases, ref, label, config):
    if ref == "xprite":
        path = args.xprite / "bench/results" / args.suite / "xprite.jsonl"
        with path.open() as f:
            records = {r["key"]: r for r in map(json.loads, f)}
        return [dict(records[c.key], revision=XPRITE, **asdict(c)) for c in cases]
    code = revision(ref)
    tools = fingerprint(
        [
            *Path(ROOT / "benchmarks").glob("*.py"),
            *Path(ROOT / "tests").glob("*.py"),
            *Path(ROOT / "assets").glob("*/*.png"),
        ]
    )
    env = [
        sys.version,
        *(
            version(name)
            for name in ("Pillow", "numpy", "scipy", "opencv-python-headless")
        ),
    ]
    data_id = hashlib.sha256(json.dumps([env, XPRITE, PIXELBENCH]).encode()).hexdigest()
    run_id = hashlib.sha256(
        json.dumps([data_id, code, tools, config], sort_keys=True).encode()
    ).hexdigest()
    cache = args.cache / "results" / (run_id + ".jsonl")
    cache.parent.mkdir(parents=True, exist_ok=True)
    inspect = args.command == "inspect" or args.profile == "visual"
    artifacts = args.output / label if inspect else None
    with tempfile.TemporaryDirectory() as tmp:
        cwd = ROOT
        if ref != "working":
            cwd = Path(tmp)
            archive = git("archive", "--format=zip", code, "proper_pixel_art")
            with zipfile.ZipFile(io.BytesIO(archive)) as z:
                z.extractall(cwd)
            if not (cwd / "proper_pixel_art/__init__.py").exists():
                raise ValueError(f"{ref} lacks the expected package")
        request = dict(
            cases=[asdict(c) for c in cases],
            workers=args.workers,
            cache=cache,
            root=args.xprite,
            data=args.cache / "datasets" / data_id,
            artifacts=artifacts,
            config=config,
        )
        job = Path(tmp) / "job.json"
        job.write_text(json.dumps(request, default=str))
        print(f"{label} {ref} ({code[:10]}) · {len(cases)} cases", flush=True)
        # The interpreter searches cwd first. Only the production package
        # comes from the archived revision. All runs use this harness.
        subprocess.run(
            [sys.executable, "-m", "benchmarks.runner", str(job)],
            cwd=cwd,
            env={**os.environ, "PYTHONPATH": str(ROOT), "OPENBLAS_NUM_THREADS": "1"},
            check=True,
        )
        rows = json.loads(job.read_text())
    return [dict(row, revision=code) for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "compare", "inspect", "ablate"])
    parser.add_argument(
        "input", nargs="?", help="case key for inspect or YAML file for ablate"
    )
    parser.add_argument(
        "--profile",
        choices=["smoke", "standard", "full", "holdout", "visual"],
        default="smoke",
    )
    parser.add_argument("--suite", choices=LOCAL + EXTERNAL)
    parser.add_argument("--category")
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--candidate", default="working")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--xprite", type=Path, default=os.getenv("XPRITE_DIR"))
    parser.add_argument("--cache", type=Path, default=ROOT / ".benchmark-cache")
    parser.add_argument(
        "--release-dir",
        type=Path,
        help="Downloaded release PNGs for the example gallery",
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "tests/outputs/benchmarks"
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    if (args.command in ("inspect", "ablate")) != bool(args.input):
        parser.error("inspect needs a case key and ablate needs a YAML file")
    args.output = args.output.resolve()
    args.cache = args.cache.resolve()
    if (
        args.candidate == "xprite"
        or args.base == "xprite"
        and args.suite not in EXTERNAL
    ):
        parser.error("Use --base xprite with --suite ai or --suite v1")
    if args.profile == "visual" and args.command == "ablate":
        parser.error("Use a scored profile with ablate")
    if args.profile == "visual" and not args.suite:
        args.suite = "examples"
    suites = (args.suite,) if args.suite else LOCAL
    if not args.suite and args.xprite:
        suites += EXTERNAL
    if set(suites).intersection(EXTERNAL):
        if not args.xprite:
            parser.error("Set --xprite PATH for external suites")
        args.xprite = args.xprite.resolve()
        datasets.check_revision(args.xprite, XPRITE)
        if "v1" in suites:
            datasets.check_revision(
                args.xprite / "bench/vendor/pixel-bench", PIXELBENCH
            )
    cases = []
    for suite in suites:
        rows = (
            datasets.external_cases(args.xprite, suite)
            if suite in EXTERNAL
            else (c for c in datasets.local_cases() if c.suite == suite)
        )
        if args.command == "inspect":
            rows = [r for r in rows if r.key == args.input]
        elif args.profile != "visual":
            rows = datasets.select(rows, args.profile)
        cases.extend(
            c for c in rows if not args.category or c.category == args.category
        )
    if not cases or args.command == "inspect" and len(cases) != 1:
        parser.error(
            "No unique selection. Check the key, profile, --suite or --xprite path."
        )
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == "ablate":
        experiments = yaml.safe_load(Path(args.input).read_text())["experiments"]
        if not isinstance(experiments, dict) or not experiments:
            parser.error("Supply at least one experiment")
        base = results(args, cases, args.candidate, "base", {})
        for i, (name, config) in enumerate(experiments.items()):
            if not isinstance(config, dict):
                parser.error(f"Expected a config mapping for {name}")
            rows = results(args, cases, args.candidate, "candidate", config)
            report.write(args.output / f"experiment-{i}", str(name), rows, base)
        return
    base = (
        None if args.command == "run" else results(args, cases, args.base, "base", {})
    )
    rows = results(args, cases, args.candidate, "candidate", {})
    report.write(
        args.output,
        args.candidate,
        rows,
        base,
        visual=args.command == "inspect" or args.profile == "visual",
        release_dir=args.release_dir,
    )


if __name__ == "__main__":
    main()
