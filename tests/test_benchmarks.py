"""The benchmark harness itself is exercised without external checkouts."""

import json

import pytest

from benchmarks import datasets, report, runner
from benchmarks.datasets import Case


def test_stratification_keeps_sources_apart():
    rows = [
        Case("ai", f"{i}-{j}", "drift", size, holdout=i == 3)
        for i in range(4)
        for j, size in enumerate(("small", "large"))
    ]
    smoke = datasets.select(rows, "smoke")
    standard = datasets.select(rows, "standard")
    assert smoke == datasets.select(rows, "smoke")
    assert len(smoke) == 1 and smoke[0] in standard
    assert {c.size_bin for c in standard} == {"small", "large"}
    assert not any(c.holdout for c in standard)
    assert datasets.select(rows, "holdout") == rows[-2:]
    assert datasets.select(rows, "full") == rows


def test_boundary_f1_uses_real_cuts_once():
    assert runner.boundary_f1([], []) == 1
    assert runner.boundary_f1([5], []) == 0
    assert runner.boundary_f1([5, 10], [5.5, 10]) == 1
    assert runner.boundary_f1([5, 10], [4.5, 5, 10]) == pytest.approx(0.8)
    assert runner.boundary_f1([5, 10], [4, 11]) == 0


def test_report_pairs_keys_and_compares_color_only_on_intersection(tmp_path):
    def row(key, exact, error):
        return dict(suite="ai", key=key, exact=exact, delta_e=error, size_bin="small")

    before = [row("a", True, 1), row("b", True, 20), row("c", False, None)]
    after = [row("c", True, 31), row("a", True, 2), row("b", False, None)]
    report.write(tmp_path, "<work>", after, before)
    entries = json.loads((tmp_path / "results.json").read_text())
    assert [entry["outcome"] for entry in entries] == [
        "improved",
        "passed",
        "regressed",
    ]
    assert "delta_e (n=1) 1.0000 → 2.0000" in (tmp_path / "summary.md").read_text()
    assert "&lt;work&gt;" in (tmp_path / "index.html").read_text()
    assert report.passed({"suite": "examples"}) is None
    assert not report.passed(dict(suite="mesh", exact=True, boundaries=False))


def test_inspect_emits_reconstruction_and_diagnostics(tmp_path):
    case = Case("reconstruction", "drift", "drift")
    row = runner.measure(case, None, None, tmp_path)
    assert report.passed(row)
    assert row["alpha"] == 1
    assert all(
        (tmp_path / f"{image}.png").exists()
        for image in ("input", "target", "result", "mesh")
    )
    d = json.loads((tmp_path / "diagnostics.json").read_text())
    assert d["method"] == "lattice"
    assert d["x"]["placement"] == "adaptive"
    assert d["seconds"]["detection"] >= 0


def test_cache_is_keyed_by_suite_and_key(tmp_path):
    keys = [Case(s, "clean-0-4", "clean") for s in ("mesh", "reconstruction")]
    path = tmp_path / "run.jsonl"
    rows = [dict(suite=c.suite, key=c.key) for c in keys]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert runner.run(keys[::-1], None, tmp_path, path, 1) == rows[::-1]
