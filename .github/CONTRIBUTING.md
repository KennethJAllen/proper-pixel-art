# Contributing to Proper Pixel Art

Thanks for contributing! Here's how to get started.

## Setup

```bash
git clone https://github.com/KennethJAllen/proper-pixel-art.git
cd proper-pixel-art
uv sync
```

## Before submitting a PR

```bash
uv run ruff format   # format
uv run ruff check    # lint
uv run pytest        # test
```

## Visual validation

Pixelation quality is judged **by eye**. Keep the original inputs and frozen
reference outputs under `assets/{name}/`. The release workflow renders the
README examples from the release commit and attaches them to the GitHub
release. Algorithm changes need no PNG commits or manual uploads.

For a PR, download the `grid-report` artifact from CI, extract it, and open
`examples/index.html`. Compare the latest release, base branch and candidate
alongside the input and detected grids. If a release image is missing, the
gallery labels the frozen reference when one exists.

When you change the algorithm, regenerate each case's result and intermediate
visualizations into the gitignored `tests/outputs/{name}/`:

```bash
uv run python scripts/gen_outputs.py
```

Review `tests/outputs/{name}/comparison.png` alongside the full-size results.
For a previous revision as the baseline, use `--baseline-dir`. See the
[benchmark instructions](../tests/MESH_BENCHMARK.md) for reconstruction,
geometry, and performance checks. The reference assets stay frozen.

### Add a new case

1. Add the input image at `assets/{name}/{name}.png`.
2. Add an entry in [`tests/cases.py`](../tests/cases.py).
3. Run `uv run python scripts/gen_outputs.py` and eyeball `tests/outputs/{name}/`.
4. Commit the input image and the `tests/cases.py` change. The next release
   includes `{name}-result.png` and `{name}-mesh.png` automatically.
5. Once that release is live, you can link the new images in the README using
   the existing `releases/latest/download/` pattern.
