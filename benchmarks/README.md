# Comparing grid recovery

From the repo root, run `uv run python -m benchmarks compare` to compare the
working tree with [PR #78](https://github.com/KennethJAllen/proper-pixel-art/pull/78)
at `60a478921636f7d8bf5d5caa3f15ebb3ddd58b80`. The default smoke run needs
only the repo and its locked dependencies. Open
`tests/outputs/benchmarks/index.html` and filter by outcome or case name.
The same directory contains `results.json` and `summary.md`. Use `--output` to
keep separate reports. The runner never switches branches.

```sh
uv run python -m benchmarks run --profile smoke
uv run python -m benchmarks compare --base main --candidate HEAD --profile standard
uv run python -m benchmarks compare --profile visual --output tests/outputs/gallery
uv run python -m benchmarks inspect drift --suite reconstruction
uv run python -m benchmarks ablate benchmarks/experiments.yaml --suite reconstruction
```

To include the published examples in a local gallery as CI does, use a fresh
download directory so older files cannot appear as current results.

```sh
released=$(mktemp -d)
gh release download --pattern '*-result.png' --dir "$released"
uv run python -m benchmarks compare --profile visual --release-dir "$released" --output tests/outputs/gallery
```

The gallery copies each available release image into the report for offline
viewing. Missing images fall back to a labeled frozen reference if available.

`inspect` renders a single key from the report, with both grids, inputs,
available targets and outputs. Use `--suite` for keys shared by multiple suites.
The diagnostics link includes the mesh and, where a target grid exists,
missing and extra cuts. Passing `diagnostics={}` to `pixelate` collects stage
times in seconds and the method used. When the detector tries a fractional
grid, each available axis includes its native edge profile, a score indexed
by candidate cell count, and the proposed uniform pitch. Confidence is a
relative spectral score. A rejected proposal can still appear in diagnostics.
Check `method` to see which path produced the result.

`ablate` compares each named config with the candidate defaults. For example,
disabling width validation bypasses the fractional fit **and** disables
width scoring in the anchor fallback. The experiment therefore measures both
changes. Use `scripts/benchmark.py` separately for fresh, single-process
performance measurements. Parallel case timings include contention.

## Data and profiles

- **mesh** uses the [108 synthetic cases](../tests/MESH_BENCHMARK.md).
  Success requires correct width, dimensions and boundaries. The CLI reports
  raw counts. Pytest also reports weighted scores.
- **reconstruction** uses 29 known targets. Success requires exact dimensions
  and correct boundaries. The report lists exact RGB, RGB mean absolute error
  on mutually visible pixels, and alpha agreement separately. These runs use
  normal color settings. `python -m tests.reconstruction` isolates sampling.
- **examples** uses the seven repository images and their color/background
  settings at native output size. These are visual comparisons without a
  ground-truth score. Config experiments supply their own settings.
- **ai** and **v1** optionally use Xprite's simulated AI and pixel-bench v1
  cases, respectively. The same 178 source artworks underlie both suites.

Smoke selects one case per category plus the seven examples. Standard includes
all local cases and one case per available external category and size group.
Both use seed 42 and exclude all variants of every fifth source in sorted
source order, starting with the first. The holdout profile selects just these
reserved external sources. Full includes all available cases. Without an
external checkout the default suites are local. Visual defaults to the
examples. Category filters apply after profile selection.

## Optional external suites

These benchmarks execute code from two pinned, local checkouts. No artwork
needs to be committed here. Use trusted checkouts with unchanged tracked files.
The following commands prepare a fresh directory for both suites.

```sh
export XPRITE_DIR=/tmp/xprite-grid-bench
git clone https://github.com/rhinoc/xprite-pixelate "$XPRITE_DIR"
git -C "$XPRITE_DIR" checkout 30416c2a9806c2a6a83e4cdfcf05ac466a08c66f
git clone https://github.com/Retro-Diffusion/pixel-bench "$XPRITE_DIR/bench/vendor/pixel-bench"
git -C "$XPRITE_DIR/bench/vendor/pixel-bench" checkout 779cfc2548ac0da5957514e76d77d8f878ecb513
uv run python -m benchmarks compare --profile full --workers 4
uv run python -m benchmarks compare --base xprite --suite ai --category gen_wobble --profile full
uv run python -m benchmarks inspect ansimuz-sv-boss-dragon__gen_wobble
```

Alternatively point `--xprite` at an existing checkout. The AI suite alone
doesn't require pixel-bench. The special baseline `xprite` uses published
measurements only, so it has no baseline renders. For Git comparisons the
harness imports each revision's package in a fresh process with the current
interpreter and dependencies. Use locally available revisions that support
the same API.

The cache in `.benchmark-cache/` uses the pinned revisions, Python and imaging
library versions for rendered inputs. Results also depend on package code,
config, harness, tests and repository images. Completed cases are flushed to
JSON Lines for reuse after interruption. A full run needs several GiB of disk.
Use `--cache` for a separate cache. Rendering inspections bypasses result caching.

## Interpreting scores

The [external scorer](https://github.com/rhinoc/xprite-pixelate/blob/30416c2a9806c2a6a83e4cdfcf05ac466a08c66f/bench/xbench/score.py)
checks visible foreground dimensions. It ignores alpha below 128, so even
a perfect score can miss translucent shadows. `within1` allows one cell per
axis. Compare ΔE only on common exact cases. Full-canvas RGB and alpha
measurements require equal output sizes. Each reported metric includes the
number of comparable cases.

We measure actual mesh boundaries against changes in the integer source
coordinate on each centerline. Ordered one-to-one matches allow half a source
pixel. The mean of horizontal and vertical F1 counts both extra and missed
cuts. Centerlines cannot describe a two-dimensional warp. This diagnostic
differs from Xprite's implied uniform grid metric. Never infer visual quality
from dimension scores alone.

## Phase 6 results against PR #78

Python 3.14.6, locked dependencies, default still-image settings. The full
comparison reuses the PR #78 scores from the earlier pinned runs. For the
final phase check we compared proposed meshes on every external input and
reran the pipeline for every changed proposal. The figures below count
cases equally. Improved means a failure became a pass, and regressed means
the reverse. The named categories are subsets of their respective suites.

| Suite or category | PR #78 | Phase 6 | Improved | Regressed |
|---|---:|---:|---:|---:|
| Local mesh | 108/108 | 108/108 | 0 | 0 |
| Local reconstruction geometry | 29/29 | 29/29 | 0 | 0 |
| Simulated AI | 1,244/1,746 (71.2%) | 1,572/1,746 (90.0%) | 346 | 18 |
| AI, large artwork | 38/270 | 171/270 | 136 | 3 |
| AI, wobble | 89/172 | 140/172 | 51 | 0 |
| Pixel-bench v1 | 1,476/7,651 (19.3%) | 6,082/7,651 (79.5%) | 4,641 | 35 |
| v1, fractional | 77/178 | 171/178 | 94 | 0 |
| v1, nonsquare | 2/178 | 161/178 | 159 | 0 |
| v1, bilinear | 1/178 | 176/178 | 175 | 0 |
| v1, drift | 53/178 | 135/178 | 86 | 4 |

The v1 result falls short of the provisional 80% goal. Local warps
(17/178) and regions with different grid offsets (8/178) often defeat a
single set of row and column boundaries. Mean ΔE on common exact cases went
from 0.650 to 0.632 on AI (1,226 cases) and 2.265 to 2.120 on v1 (1,441).
The reserved sources scored 187/198 on AI and 721/860 on v1. Treat these
as descriptive subsets since the full suites were also used in exploration.

### How the detector was selected

- On 20 development bilinear cases, the largest in-phase first derivative
  peak recovered both dimensions three times. Curvature at cell centers
  recovered all 20. On sharp sprites, using both unconditionally could
  shift the grid by half a cell. The detector measures peak sharpness first.
- A fixed count across the image works well for uniform scaling. On the
  20 development drift cases, scoring only the first derivative spectrum
  recovered four. A prototype that also traced sharp local peaks recovered
  14. These were canvas dimension probes before color processing.
- A fine grid can follow a harmonic of a coarser grid. Check autocorrelation
  and compare edge evidence at the proposed cuts and at the opposite phase.
  This restored the local anchor path for Bat, Blob and Ash. Keeping the
  fallback also preserves explicit-width and video behavior.
- The repository example settings produced byte-identical PNGs for Ash,
  Bat, Blob and Pumpkin. Anchor and Demon changed pixels at the same size.
  Mountain changed from 126×81 to 119×77 before output scaling. Review
  the gallery before treating these visual changes as improvements.

### Cost

Medians of three alternating runs per revision in fresh processes on the
same Linux host, excluding fixture creation. Peak RSS includes setup.

| 1024×1024 input | Seconds before / after | Peak MiB before / after |
|---|---:|---:|
| Regular grid from `scripts/benchmark.py --case 1024` | 0.45 / 0.47 | 245 / 246 |
| Bilinear resize | 0.61 / 0.74 | 260 / 283 |

The second probe used `np.random.default_rng(42).integers(0, 256, (105, 121, 3), np.uint8)`
and Pillow bilinear resizing. PR #78 returned 88×85. The new path recovered
121×105 and includes the first import of the peak finder.
