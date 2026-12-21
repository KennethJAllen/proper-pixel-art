# Synthetic mesh quality benchmark

See the [benchmark CLI](../benchmarks/README.md) to compare revisions on this corpus, reconstruction cases, repository examples and optional external suites.

Run the opt-in quality suite:

```sh
uv run pytest tests/test_mesh_benchmark.py --run-mesh-benchmark --mesh-report-dir=/tmp/mesh-report -q --tb=short
```

Ordinary `uv run pytest` deselects these cases. When explicitly enabled, quality
failures are normal pytest failures with a nonzero exit status. CI runs them in a
separate job with `continue-on-error: true` on the benchmark step; quality failures
do not fail the job or workflow, but setup and dependency-installation failures do.
Keep this advisory job out of required branch-protection checks. Existing unit tests
continue to gate normally, including tests of the reporting logic.

The terminal and GitHub Actions job summary show counts and pass rates by family,
separate weighted pass rates for width, dimensions, boundaries, and all metrics,
and every failing case's expected/detected width and cell counts.
Locally, `--mesh-report-dir` saves `summary.md` and detailed `results.json`
(including weights, corpus/metrics versions, timings, expected/detected lines,
cell counts, per-axis matching statistics, and failure messages).
CI publishes the Markdown summary; detailed assertions remain in its logs.
An incomplete run has no overall weighted score. Use `-k texture` to focus on a
family, or `-k texture-1-6` to replay the width-6 texture regression.

## What the score means

Corpus v2 contains 108 deterministic images with source pixel widths of at least
**4 pixels**. Width-2 and width-3 cases are excluded. Clean, blur, and noise use
widths 4, 6, 9, and 13; the other families use widths 6 and 10. Retained images
are byte-for-byte identical to their corpus-v1 counterparts: filtering happens
after replaying the original RNG sequence. Scores across corpus versions are
not directly comparable because the evaluated population changed.
Metrics v3 measures geometry in full scaled coordinates. The width diagnostic
remains unchanged. Each case computes all three metrics before asserting, so a width
failure cannot prevent geometry measurements. A case passes only if all three
metrics pass, but CI remains advisory:

- **Width:** exact construction width in source-image pixels.
- **Dimensions:** exact column/row counts for the full latent grid, including
  partial cells. Counts are derived from construction geometry, not hardcoded to
  16 by 12 after cropping.
- **Boundaries:** one-to-one matching of interior detected/expected lines within
  **0.5 source pixels**, plus outer-extent and strict-ordering checks. Passing
  requires no missed or extra boundaries on either axis. This tolerance is an
  explicit localization allowance, not fitted to make current outputs pass.

The oracle transforms the construction grid by the input crop offset
(`x=2, y=1` for the offset family) and the actual detector scale. The detector
ignores the configured border for evidence only. The mesh covers the complete
scaled image, from zero through the exclusive width and height. Metrics v2
used cropped coordinates and an inclusive final index. Compare geometry
scores only within a metrics version.

Matching maximizes the number of one-to-one matches, then minimizes total
localization error. Extra lines cannot inflate recall without reducing precision.
The JSON includes per-axis precision, recall, missing/extra coordinates, and mean
and maximum displacement of matched lines in source pixels. Coordinates in
`expected_lines`, `detected_lines`, and missing/extra lists are in full
scaled image space. Matched displacement alone can hide misses, so always read
it alongside missing/extra counts. Outer-extent displacement is reported separately.

Different reported widths can produce identical meshes: they should then have
identical geometry scores. Conversely, the correct width can still produce a bad
mesh. The weighted width score remains separately available for comparison with
metrics v1; the new all-metrics score must not be compared directly with the old
width-only score.

Sparse/striped content can make the latent grid ambiguous, including boundaries
with no visible color transition. This benchmark measures recovery of the known
construction grid, not whether every boundary is identifiable from the image.
None of these metrics evaluates palette selection or final visual quality, or
estimates the probability of success for users.

The families are random flat cells (clean), mild blur, mild Gaussian noise,
sparse foreground cells, stripes, checkerboards, periodic within-cell texture,
low contrast, and an off-grid crop. The texture probe uses a fixed four-sample
sinusoid and is deliberately adversarial; it is not a model of all natural
textures or generated art. These cases do not cover transparency, color-only
edges, JPEG artifacts, animation, or large-image resource usage.

## Weighting relevance

`tests/mesh_weights.json` supplies illustrative relative weights:

- Clean, blur, and noise: 20 each.
- Sparse, low contrast, and off-grid crops: 10 each.
- Stripes and checkerboards: 4 each.
- Periodic texture stress: 2.

These are editable priorities, not empirical estimates of image prevalence.
The overall score is `sum(weight * family_pass_rate) / sum(weight)`; adding more
samples to a family must not grant it more influence. Zero weights exclude a
family from the weighted score but leave its failures visible. All nine keys
are required; weights must be finite, nonnegative, with positive total.

Try another profile without editing the default:

```sh
uv run pytest tests/test_mesh_benchmark.py --run-mesh-benchmark --mesh-weights=/path/to/weights.json --mesh-report-dir=/tmp/mesh-report-alternative -q
```

Calibrate weights using opt-in user examples and historical issue inputs, while
recognizing that issue reports overrepresent failures. Use representative usage
samples to estimate prevalence; treat severity/business priorities separately.
Keep a held-out real-image corpus and review visual outputs independently. Compare
results under several plausible weight profiles: an improvement that disappears
under small weight changes is weaker evidence. Always inspect per-family failures,
even when their weight is small, and keep a fixed reference profile across releases.
Do not lower a weight merely because the detector fails those cases.

To compare algorithm revisions, use the same corpus, weight profile, and dependency
environment. Changing RNG loop order changes the generated images; preserve the
original RNG stream and introduce a new corpus version for generator changes. The original known
texture regressions remain advisory here; promote agreed supported behavior to
ordinary regression tests when fixing it.

## End-to-end reconstruction and performance

Run the following commands with the same lockfile and hardware for each revision.

```sh
uv run python -m tests.reconstruction --json /tmp/reconstruction.json
uv run python scripts/benchmark.py
```

The reconstruction report runs both color methods through the public image API.
It disables dominant-color merging and allows 256 palette entries to isolate
sampling errors. It compares full-image boundaries in scaled coordinates,
including the exclusive right and bottom endpoints. Exact RGB is the fraction
of mutually visible pixels matching all channels, MAE is mean absolute channel
error (0–255), and alpha is the fraction of exact alpha matches. A dash means
sizes disagree or no pixels are jointly visible. Inspect size and alpha alongside
RGB. The flat image has no identifiable spacing and a one-cell target.
The extra stress cases are separate from the weighted mesh corpus.

The performance script runs each case in a fresh process on Linux or macOS.
It prints JSON lines with elapsed seconds, peak process RSS in MiB (including
setup), and throughput for a 12-frame 512×512 GIF converted to MP4. Timings
exclude fixture preparation. Select one probe with e.g. `--case 512`. Older revisions can require several GiB for the 2048 probe. These measurements are advisory.

For a visual comparison, run `uv run python scripts/gen_outputs.py --output-dir /tmp/before`
on the base revision with the comparison tooling installed. On the candidate
run `uv run python scripts/gen_outputs.py --baseline-dir /tmp/before`.
Each case's comparison.png shows input, previous result, current result, and
mesh. Without a baseline directory the frozen examples are used where available.

## Detector and sampling experiments against PR #77

Reference revision `bd510ac`, Python 3.14.6, locked dependencies. The corpus,
weight profile and geometry metrics stayed fixed. The first rows below are
experiments on the reference detector. Each row changes only the indicated
stage or stages. All counts are out of 108.

| Change | Width | Dimensions | All |
| --- | ---: | ---: | ---: |
| Reference | 104 | 99 | 98 |
| No closing (1×1 kernel) | 102 | 100 | 99 |
| No Hough anchors (outer bounds only) | 108 | 108 | 108 |
| No Hough anchors or width scoring | 108 | 108 | 108 |
| Zero gradient profiles | 73 | 69 | 67 |
| No autocorrelation | 82 | 78 | 68 |
| No snapping | 103 | 99 | 97 |
| No outlier trimming | 103 | 99 | 98 |
| No width scoring | 104 | 99 | 98 |
| No oversized-gap repair | 104 | 99 | 98 |
| Native-scale detection | 94 | 98 | 52 |
| No border crop | 106 | 100 | 99 |
| First differences | 80 | 78 | 78 |
| First differences without Hough | 80 | 80 | 80 |
| Plateau peaks without Hough, peak spacing preferred | 106 | 106 | 106 |
| Regular-grid shortcut with irregular-grid fallback | 108 | 108 | 108 |

First differences lost every blur case. Applying one global period to real
art can miss local drift, even when both axes give the same period. For
example, using only the period and snapping on Ash gave 54×61 cells versus
52×60 on the reference. The shortcut therefore requires at least two peaks
above half the maximum on each axis, all at one offset per axis. The fallback
keeps line anchors and validation. The double-width and widened-gap unit
tests cover failures absent from this corpus.

The two noise and eight texture failures were recovered. In the separate
reconstruction report both methods recovered the 16×12 equal-luminance case
exactly. All other report rows and all seven example result PNGs matched the
reference. Color-only edges in images with varying luminance can still be
missed.

### Color selection

Using the known construction cells from the blur and noise families, the
following are mean absolute errors in grayscale levels across 3,840 cells per
family. These probes isolate color selection before merging. The center crop
drops a quarter of the width (rounded down) from each side. Both bin methods
take the median in the winning bin of width 52.

| Estimator | Blur | Noise |
| --- | ---: | ---: |
| Median | 2.72 | 1.27 |
| Center median | 0.40 | 2.07 |
| Single bin grid | 2.55 | 1.89 |
| Two offset grids | 2.65 | 1.29 |

The center crop trades away noise resistance. A separate greedy merge trial
visited visible colors in decreasing frequency, snapping to the nearest
existing representative within 12 RGB units. It changed four of seven
examples processed in dominant mode, reducing Pumpkin from 126 colors to
78. Neither trial justified changing the default color rules.

### Local performance

Medians of three runs of `scripts/benchmark.py` per revision on the same
Linux host. Each row includes detection and color processing. Video uses
the script's 12-frame GIF-to-MP4 conversion.

| Probe | Seconds before | Seconds after | Peak MiB before | Peak MiB after |
| --- | ---: | ---: | ---: | ---: |
| 512 | 0.72 | 0.41 | 286 | 229 |
| 1024 | 1.95 | 0.51 | 841 | 245 |
| 2048 | 8.12 | 1.22 | 2996 | 263 |
| Video | 5.88 | 1.25 | 321 | 152 |

Video throughput rose from 2.04 to 9.63 FPS. These are regular grids.
Irregular inputs can trigger additional scoring. The batch target limits
color work to about 131,072 sample intersections, with a minimum of one
complete mesh row. Very tall cells can exceed that target. GIF export still
holds processed frames in memory.
