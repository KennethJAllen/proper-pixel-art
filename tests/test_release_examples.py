"""Keep the README, release assets and offline review gallery in sync."""

import re

import pytest
from PIL import Image, UnidentifiedImageError

from benchmarks import report
from scripts.gen_outputs import release_files, stage_release
from tests.cases import ASSETS, PIXELATE_PNG_CASES, ROOT


def test_readme_uses_published_example_names():
    readme = (ROOT / "README.md").read_text()
    prefix = (
        "https://github.com/KennethJAllen/proper-pixel-art/releases/latest/download/"
    )
    images = re.findall(r'<img src="([^"]+)"', readme)
    published = {url.removeprefix(prefix) for url in images if url.startswith(prefix)}
    assert {"mountain-result.png", "blob-mesh.png", "blob-lines.png"} <= published
    assert published <= dict(release_files()).keys()
    for url in images:
        if "/assets/" in url:
            assert url.rsplit("/", 1)[-1] not in {
                "result.png",
                "mesh.png",
                "edges.png",
                "closed_edges.png",
                "lines.png",
            }


def test_release_stages_only_expected_images(tmp_path):
    rendered, output = tmp_path / "rendered", tmp_path / "release"
    expected = {}
    for case in PIXELATE_PNG_CASES:
        folder = rendered / case
        folder.mkdir(parents=True)
        (folder / "comparison.png").write_bytes(b"local only")
        steps = ["result", "mesh"]
        if case == "blob":
            steps.extend(["edges", "closed_edges", "lines"])
        for step in steps:
            path = folder / f"{step}.png"
            Image.new("L", (1, 1), len(expected)).save(path)
            expected[f"{case}-{step}.png"] = path.read_bytes()
    stage_release(rendered, output)
    assert {p.name: p.read_bytes() for p in output.iterdir()} == expected
    with pytest.raises(FileExistsError):
        stage_release(rendered, output)
    with pytest.raises(ValueError, match="frozen"):
        stage_release(rendered, ASSETS)
    (rendered / "bat/result.png").write_bytes(b"not a PNG")
    with pytest.raises(UnidentifiedImageError):
        stage_release(rendered, tmp_path / "invalid")


def test_gallery_copies_available_release_and_labels_fallback(tmp_path):
    release = tmp_path / "ash-result.png"
    Image.new("L", (1, 1)).save(release)
    rows = [
        dict(suite="examples", key=name, size_bin="small", size=[1, 1])
        for name in ("ash", "bat", "unreleased")
    ]
    folder = tmp_path / "report"
    report.write(folder, "review", rows, rows, visual=True, release_dir=tmp_path)
    html = (folder / "index.html").read_text()
    assert html.count("Latest release") == html.count("Frozen reference") == 1
    for name, source in [("ash", release), ("bat", ASSETS / "bat/result.png")]:
        path = f"reference/examples/{name}/result.png"
        assert path in html
        assert (folder / path).read_bytes() == source.read_bytes()
    assert "reference/examples/unreleased/" not in html
