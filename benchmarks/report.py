"""Paired case reporting. Unlabelled real images never earn a quality score."""

import json
import shutil
from collections import defaultdict
from html import escape
from statistics import mean

from tests.cases import ASSETS


def passed(row):
    if row["suite"] == "examples":
        return None
    return bool(
        row["exact"] and row.get("boundaries", True) and row.get("width_passed", True)
    )


def transition(before, after):
    if passed(after) is None:
        return "visual"
    if before and passed(before) != passed(after):
        return "improved" if passed(after) else "regressed"
    return "passed" if passed(after) else "failed"


def describe(rows):
    if not rows or passed(rows[0]) is None:
        return "—"
    count = sum(map(passed, rows))
    return f"{count}/{len(rows)} ({count / len(rows):.1%})"


def summary(pairs):
    groups = defaultdict(list)
    for pair in pairs:
        groups[pair[1]["suite"]].append(pair)
    lines = [
        "| Suite | Base | Candidate | Improved | Regressed |",
        "|---|---:|---:|---:|---:|",
    ]
    for suite, group in groups.items():
        states = [transition(*p) for p in group]
        old = [b for b, _ in group if b]
        new = [a for _, a in group]
        lines.append(
            f"| {suite} | {describe(old)} | {describe(new)} | {states.count('improved')} | {states.count('regressed')} |"
        )
    for suite, group in groups.items():
        for metric in (
            "within1",
            "delta_e",
            "exact_rgb",
            "mae",
            "alpha",
            "boundary_f1",
        ):
            matched = [
                (b, a)
                for b, a in group
                if a.get(metric) is not None and (not b or b.get(metric) is not None)
            ]
            if not matched:
                continue
            means = []
            for values in zip(*matched, strict=True):
                if values[0]:
                    means.append(
                        f"{mean(mean(v[metric]) if metric == 'boundary_f1' else v[metric] for v in values):.4f}"
                    )
            lines.append(f"\n{suite} {metric} (n={len(matched)}) {' → '.join(means)}")
    return "\n".join(lines)


def gallery(row, show_base, folder, release_dir):
    path = escape(row["suite"] + "/" + row["key"])

    def thumb(prefix, file, label):
        src = f"{prefix}/{path}/{file}.png"
        return f'<figure><a href="{src}"><img loading="lazy" src="{src}"></a><figcaption>{label}</figcaption></figure>'

    images = [thumb("candidate", "input", "Input")]
    if row["suite"] == "examples" and release_dir is not None:
        key = row["key"]
        references = [
            (release_dir / f"{key}-result.png", "Latest release"),
            (ASSETS / key / "result.png", "Frozen reference"),
        ]
        for source, label in references:
            if source.is_file():
                target = folder / "reference" / "examples" / key / "result.png"
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                images.append(thumb("reference", "result", label))
                break
    if row["suite"] not in ("mesh", "examples"):
        images.append(thumb("candidate", "target", "Target"))
    for file, suffix in [("result", ""), ("mesh", " grid")]:
        if show_base:
            images.append(thumb("base", file, "Base" + suffix))
        images.append(thumb("candidate", file, "Candidate" + suffix))
    return (
        "<div>"
        + "".join(images)
        + f'<a href="candidate/{path}/diagnostics.json">Diagnostics</a></div>'
    )


def write(folder, title, rows, base=None, visual=False, release_dir=None):
    folder.mkdir(parents=True, exist_ok=True)
    previous = {(r["suite"], r["key"]): r for r in base or []}
    pairs = [
        (previous[(r["suite"], r["key"])] if base is not None else None, r)
        for r in rows
    ]
    entries = [dict(outcome=transition(b, a), base=b, candidate=a) for b, a in pairs]
    (folder / "results.json").write_text(json.dumps(entries, indent=2) + "\n")
    text = summary(pairs)
    (folder / "summary.md").write_text(text + "\n")
    print(title, text, folder / "index.html", sep="\n")
    html = [
        f"""<!doctype html><meta charset=utf-8><title>Grid recovery</title>
    <style>body{{font:16px system-ui;margin:3%}}pre{{overflow:auto}}input,select{{font:inherit;padding:.4em}}article{{padding:.6em;border-bottom:1px solid #aaa}}
    .regressed{{background:#ffefed}}.improved{{background:#e2faec}}div{{display:flex;flex-wrap:wrap;align-items:center}}
    figure{{margin:5px}}img{{width:235px;max-height:310px;object-fit:contain;image-rendering:pixelated;background:#eee}}</style>
    <h1>Grid recovery · {escape(title)}</h1><pre>{escape(text)}</pre>
    <p>Mesh cases require width, dimensions and cuts. Reconstruction cases require dimensions and cuts.
    AI and v1 compare visible dimensions. Examples have no ground truth.</p>
    <input id=q type=search placeholder="Suite, key, size or category">
    <select id=state><option value="">All outcomes</option><option>regressed</option><option>improved</option><option>failed</option><option>passed</option><option>visual</option></select>
    <span id=count></span> · <a href="results.json">Case metrics</a>"""
    ]

    def size(row):
        if not row:
            return "—"
        if row.get("cols"):
            return f"{row['cols']}×{row['rows']}"
        return "×".join(map(str, row.get("size", []))) or "—"

    for item in entries:
        a, b = item["candidate"], item["base"]

        label = escape(
            f"{a['suite']} · {a['key']} · {a['size_bin']} · {size(b)} → {size(a)}"
        )
        state = item["outcome"]
        if a.get("gt_cols"):
            label += f" · target {a['gt_cols']}×{a['gt_rows']}"
        if a.get("boundary_f1"):
            label += f" · cut F1 {mean(a['boundary_f1']):.3f}"
        images = gallery(a, b and "size" in b, folder, release_dir) if visual else ""
        html.append(
            f'<article class="{state}"><b>{state}</b> {label}{images}</article>'
        )
    html.append("""<script>
    const q=document.querySelector('#q'), state=document.querySelector('#state'), rows=document.querySelectorAll('article')
    function filter(){
      let shown=0
      for(const r of rows){
        r.hidden=(state.value && state.value!==r.className)||!r.textContent.toLowerCase().includes(q.value.toLowerCase())
        if(!r.hidden)shown++
      }
      document.querySelector('#count').textContent=shown+' cases'
    }
    q.oninput=state.onchange=filter
    filter()
    </script>""")
    (folder / "index.html").write_text("\n".join(html))
