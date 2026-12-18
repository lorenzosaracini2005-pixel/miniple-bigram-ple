"""MiniPLE Step 5 (M4): figures and tables from the shared Step 4/5 files.

Usage (from a folder with the input files):
    python3 make_figures.py --curves step4_validation_curves.csv --bench step4_benchmarks.csv \
        [--bins bins_cand_s1337.json bins_cand_s1338.json bins_ablation_s1337.json] \
        [--knockout knockout_cand_s1337.json knockout_ablation_s1337.json] \
        [--metrics control_supplied_v1.1.0.metrics.jsonl cand_s1337.metrics.jsonl ...] --out figures

Needs only numpy, pandas and matplotlib. Every figure is written as PNG (200 dpi) and PDF.
Figures 1-4 use the Step 4 files; figures 5 and 6 are made only when the bins / knockout
JSON files of Step 5 (a) and (c) are given. No number is estimated or simulated: every
value comes from the input files or from the cost list below (Step 4 summary email,
2026-12-04, and the proposal ledger v0.2.3).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DELTA = 0.005            # pre-registered noise threshold (nats), fixed 2026-12-02
MIX_START = 1.5e9        # data mix starts (tokens)
DECAY_START = 2.1e9      # decay starts (tokens)

# Fixed identity per run (never by rank). Validated categorical slots 1-3 (light mode);
# the control is the neutral reference ink. Line styles are a secondary encoding.
RUNS = {
    "control":        {"label": "control (64/0, seed 1337)",   "color": "#4d4d4d", "ls": "-",  "marker": None},
    "cand_s1337":     {"label": "candidate 32/32, seed 1337",  "color": "#257de0", "ls": "-",  "marker": "o"},
    "cand_s1338":     {"label": "candidate 32/32, seed 1338",  "color": "#f47230", "ls": "--", "marker": "s"},
    "ablation_s1337": {"label": "ablation 0/64, seed 1337",    "color": "#00b894", "ls": "-.", "marker": "^"},
}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

# Cost table. Step 4: Step 4 summary email (2026-12-04). Pilots: GPU-hours from the
# proposal ledger v0.2.3; the dollar cost is filled only where a member reported it.
COSTS = [
    # step, item, member, hardware, gpu_hours, usd, note
    ("3", "P0 pilot, control, seed 1337", "M1", "Modal A10", 2.0, 2.38, "about; 1 resume (150 updates replayed)"),
    ("3", "P1 pilot, control, seed 1338", "M2", "Modal A10", 1.9, 2.24, "about"),
    ("3", "P2 pilot, candidate 32/32", "M3", "Modal A10", 1.9, 2.21, ""),
    ("3", "P3 pilot, ablation 0/64", "M4", "Modal A10", 1.9, 2.29, ""),
    ("4", "cand_s1337 (primary run)", "M3", "Vast RTX 3090", 10.8, 3.60, "training GPU-hours"),
    ("4", "cand_s1338 (seed check)", "M1", "Vast RTX 3090", 10.2, 3.61, "training GPU-hours"),
    ("4", "ablation_s1337", "M2", "Vast RTX 3090", 11.1, 5.20, "training GPU-hours"),
    ("4", "control re-score + benchmarks", "M4", "Vast RTX 3090", None, 0.62, "no training"),
    ("5", "per-token CE, knock-outs, bigram counts", "all", "Modal A10 / CPU", None, 0.33, "about: 0.017 + 0.15 (coordinator tests) + 0.066 + 0.100 + 0"),
    ("6", "control_s1338 (exploratory extra control seed)", "M3", "Vast RTX 3090", 17.6, 4.92, "200 W power limit; training GPU-hours"),
    ("-", "control training (supplied v1.1.0)", "instructor", "RTX 3090", 10.6, None, "not paid by the team"),
]


def style_axes(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b3b3b3")
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)


def stage_lines(ax, ymax_text=True):
    for (x, name), y in zip(((MIX_START, "data mix starts (1.5B)"), (DECAY_START, "decay starts (2.1B)")),
                            (0.98, 0.91)):
        ax.axvline(x / 1e9, color="#8c8c8c", linewidth=1, linestyle=":")
        if ymax_text:
            ax.text(x / 1e9 + 0.02, y, name, transform=ax.get_xaxis_transform(),
                    va="top", ha="left", fontsize=8, color=TEXT2,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1))


def end_labels(ax, x, values: dict, fmt: str, min_gap_frac: float = 0.045):
    """Value labels at the right end of the lines, spread apart so they never overlap."""
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * min_gap_frac
    items = sorted(values.items(), key=lambda kv: kv[1])
    ys = []
    for _, v in items:
        ys.append(max(v, ys[-1] + gap) if ys else v)
    for (run, v), y in zip(items, ys):
        ax.annotate(fmt.format(v), xy=(x, v), xytext=(x + 0.04, y), textcoords="data",
                    fontsize=8, color=TEXT, va="center", annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=RUNS[run]["color"], lw=0.8))


def save(fig, out: Path, name: str) -> list[Path]:
    paths = [out / f"{name}.png", out / f"{name}.pdf"]
    fig.savefig(paths[0], dpi=200, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight")
    plt.close(fig)
    return paths


def fig1_ce(curves: pd.DataFrame, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1]})
    x = curves["tokens"] / 1e9
    for ax, zoom in zip(axes, (False, True)):
        sel = (curves["tokens"] >= MIX_START) if zoom else slice(None)
        for run, s in RUNS.items():
            ax.plot(x[sel], curves[f"ce_{run}"][sel], color=s["color"], linestyle=s["ls"],
                    linewidth=2 if run != "control" else 2.4, label=s["label"])
        style_axes(ax)
        ax.set_xlabel("training tokens (billions)")
        stage_lines(ax)
    axes[0].set_ylabel("validation CE (nats, full vocabulary)")
    axes[0].set_title("All 74 scheduled validations", fontsize=10, color=TEXT, loc="left")
    axes[1].set_title("Zoom: tokens >= 1.5B", fontsize=10, color=TEXT, loc="left")
    # direct labels at the right end of the zoom
    last = curves.iloc[-1]
    end_labels(axes[1], last["tokens"] / 1e9, {r: last[f"ce_{r}"] for r in RUNS}, "{:.4f}")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8.5, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Figure 1. Validation cross-entropy vs training tokens (frozen val_l2.bin, 128 x 2048)",
                 fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return save(fig, out, "fig1_ce_vs_tokens")


def fig2_delta(curves: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = curves["tokens"] / 1e9
    ax.axhspan(-DELTA, DELTA, color="#d9d9d9", alpha=0.6, linewidth=0, label=f"±δ = ±{DELTA} nats")
    ax.axhline(0, color="#4d4d4d", linewidth=1.2)
    for run in ("cand_s1337", "cand_s1338", "ablation_s1337"):
        s = RUNS[run]
        ax.plot(x, curves[f"delta_{run}"], color=s["color"], linestyle=s["ls"], linewidth=2,
                marker=s["marker"], markersize=3.5, label=s["label"])
    style_axes(ax)
    stage_lines(ax)
    ax.set_xlabel("training tokens (billions)")
    ax.set_ylabel("Δ CE = run − control (nats)\nnegative = lower CE than control")
    last = curves.iloc[-1]
    end_labels(ax, last["tokens"] / 1e9,
               {r: last[f"delta_{r}"] for r in ("cand_s1337", "cand_s1338", "ablation_s1337")}, "{:+.4f}",
               min_gap_frac=0.035)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4)
    ax.set_title("Figure 2. Difference from the control at each scheduled validation, with the pre-registered band ±δ",
                 fontsize=10.5, color=TEXT, loc="left")
    fig.tight_layout()
    return save(fig, out, "fig2_delta_vs_tokens")


def bench_table(bench: pd.DataFrame, out: Path):
    tasks = [("hellaswag", "HellaSwag"), ("piqa", "PIQA"), ("arc_easy", "ARC-Easy"), ("arc_challenge", "ARC-Challenge")]
    order = ["control", "cand_s1337", "cand_s1338", "ablation_s1337"]
    rows = []
    for key, name in tasks:
        t = bench[bench["task"] == key].set_index("run")
        metric = t["headline_metric"].iloc[0]
        c, cse = t.loc["control", metric], t.loc["control", f"{metric}_stderr"]
        row = {"task": name, "n": int(t["n"].iloc[0]), "metric": metric}
        for r in order:
            v, se = t.loc[r, metric], t.loc[r, f"{metric}_stderr"]
            row[f"{r}"] = round(100 * v, 2)
            row[f"{r}_stderr"] = round(100 * se, 2)
            if r != "control":
                # Unrounded: each value is rounded once, only when it is displayed.
                row[f"{r}_diff"] = 100 * (v - c)
                row[f"{r}_z"] = (v - c) / np.sqrt(se ** 2 + cse ** 2)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / "table3_benchmarks.csv", index=False)

    head = ["Task (n)", "Metric", "control", "cand_s1337", "cand_s1338", "ablation_s1337"]
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    cells = []
    for _, r in df.iterrows():
        line = [f"{r['task']} ({r['n']:,})", r["metric"], f"{r['control']:.2f} ± {r['control_stderr']:.2f}"]
        for run in order[1:]:
            line.append(f"{r[run]:.2f} ± {r[run + '_stderr']:.2f} ({r[run + '_diff']:+.2f}, z {r[run + '_z']:+.1f})")
        md.append("| " + " | ".join(line) + " |")
        cells.append(line)
    note = ("Zero-shot, full sets (no --limit), headline metric in points ± stderr; "
            "in brackets: difference from the control and z = difference / combined stderr.")
    (out / "table3_benchmarks.md").write_text("\n".join(md) + "\n\n" + note + "\n")

    fig, ax = plt.subplots(figsize=(12.5, 3.0))
    ax.axis("off")
    two_line = [[c.replace(" (", "\n(") for c in row] for row in cells]
    tab = ax.table(cellText=two_line, colLabels=head, loc="center", cellLoc="center")
    tab.auto_set_font_size(False)
    tab.set_fontsize(8.5)
    tab.scale(1, 2.6)
    tab.auto_set_column_width(list(range(len(head))))
    for (i, j), cell in tab.get_celld().items():
        cell.set_edgecolor("#d0d0d0")
        if i == 0:
            cell.set_text_props(weight="bold", color=TEXT)
            cell.set_facecolor("#f2f2f2")
    ax.set_title("Table 3. Zero-shot benchmarks (points ± stderr; difference vs control, z)",
                 fontsize=10.5, color=TEXT, loc="left")
    fig.text(0.01, 0.02, note, fontsize=7.5, color=TEXT2)
    return [out / "table3_benchmarks.csv", out / "table3_benchmarks.md", *save(fig, out, "table3_benchmarks")]


def cost_table(out: Path):
    df = pd.DataFrame(COSTS, columns=["step", "item", "member", "hardware", "gpu_hours", "usd", "note"])
    df.to_csv(out / "table4_costs.csv", index=False)
    fmt = lambda v, p: "-" if v is None or (isinstance(v, float) and np.isnan(v)) else p.format(v)
    rows = [[r.step, r.item, r.member, r.hardware, fmt(r.gpu_hours, "{:.1f}"), fmt(r.usd, "${:.2f}"), r.note]
            for r in df.itertuples()]
    s4 = df[(df.step == "4")]
    total = ["4", "Step 4 total (Vast)", "", "", f"{s4.gpu_hours.sum():.1f}", f"${s4.usd.sum():.2f}", "training GPU-hours"]
    rows.insert(8, total)  # Step 4 total right after the Step 4 rows
    head = ["Step", "Item", "Member", "Hardware", "GPU-hours", "Cost", "Note"]
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    note = ("'-' = not reported. Pilot GPU-hours from the proposal ledger v0.2.3, pilot costs from the members' Step 3 "
            "reports; Step 4 from the Step 4 summary (2026-12-04); Step 5 from the Step 5 summary (2026-12-07). "
            "All Modal work ran on the free monthly credit (billed $0); Vast was paid.")
    (out / "table4_costs.md").write_text("\n".join(md) + "\n\n" + note + "\n")

    fig, ax = plt.subplots(figsize=(12.5, 3.6))
    ax.axis("off")
    tab = ax.table(cellText=rows, colLabels=head, loc="center", cellLoc="left")
    tab.auto_set_font_size(False)
    tab.set_fontsize(8.5)
    tab.scale(1, 1.45)
    for (i, j), cell in tab.get_celld().items():
        cell.set_edgecolor("#d0d0d0")
        if i == 0 or i == 9:
            cell.set_text_props(weight="bold", color=TEXT)
            cell.set_facecolor("#f2f2f2")
    tab.auto_set_column_width(list(range(len(head))))
    ax.set_title("Table 4. Compute cost", fontsize=10.5, color=TEXT, loc="left")
    fig.text(0.01, 0.01, note, fontsize=7.5, color=TEXT2)
    return [out / "table4_costs.csv", out / "table4_costs.md", *save(fig, out, "table4_costs")]


def run_name(path: str, data: dict) -> str:
    for r in RUNS:
        if r in Path(path).name or r in str(data.get("run_npy", "")) or r in str(data.get("checkpoint", "")):
            return r
    raise SystemExit(f"cannot tell the run of {path}")


def fig5_bins(paths: list[str], out: Path):
    data = {}
    for p in paths:
        d = json.loads(Path(p).read_text())
        data[run_name(p, d)] = d
    runs = [r for r in ("cand_s1337", "cand_s1338", "ablation_s1337") if r in data]
    bins = list(next(iter(data.values()))["bins"].keys())
    fig, ax = plt.subplots(figsize=(11, 4.6))
    width = 0.8 / len(runs)
    xs = np.arange(len(bins))
    for k, r in enumerate(runs):
        b = data[r]["bins"]
        est = np.array([b[n]["mean_delta"] for n in bins], float)
        lo = np.array([b[n]["ci95"][0] for n in bins], float)
        hi = np.array([b[n]["ci95"][1] for n in bins], float)
        pos = xs - 0.4 + width * (k + 0.5)
        ov = data[r]["overall"]
        label = (f"{RUNS[r]['label']}; overall, all 262,144 positions: {ov['mean_delta']:+.4f} "
                 f"[{ov['ci95'][0]:+.4f}, {ov['ci95'][1]:+.4f}]")
        ax.bar(pos, est, width=width * 0.9, color=RUNS[r]["color"], label=label,
               edgecolor="white", linewidth=1)
        ax.errorbar(pos, est, yerr=[est - lo, hi - est], fmt="none", ecolor=TEXT, elinewidth=1, capsize=2.5)
    ax.axhline(0, color="#4d4d4d", linewidth=1.2)
    counts = [next(iter(data.values()))["bins"][n]["positions"] for n in bins]
    ax.set_xticks(xs, [f"{n}\n{c:,} pos." for n, c in zip(bins, counts)])
    ax.text(0.0, -0.2, f"The 7 bins cover {sum(counts):,} positions (the first position of each of the 128 "
            "sequences has no previous token); the overall values in the legend cover all 262,144 positions.",
            transform=ax.transAxes, fontsize=7.5, color=TEXT2, va="top")
    style_axes(ax)
    ax.set_xlabel("training-sample count of the input bigram (x[i-1], x[i]), first 100M tokens of stage1_l2.bin")
    ax.set_ylabel("mean Δ CE per token (nats)\nrun − control; negative = better")
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    ax.set_title("Figure 5. Per-token Δ CE by bigram training frequency, with 95% bootstrap intervals "
                 "(2,000 resamples over the 128 sequences)", fontsize=10.5, color=TEXT, loc="left")
    fig.tight_layout()
    rows = [{"run": r, "bin": n, **{k: v for k, v in data[r]["bins"][n].items() if k != "ci95"},
             "ci95_low": data[r]["bins"][n]["ci95"][0], "ci95_high": data[r]["bins"][n]["ci95"][1]}
            for r in runs for n in bins]
    pd.DataFrame(rows).to_csv(out / "fig5_bins_data.csv", index=False)
    return [out / "fig5_bins_data.csv", *save(fig, out, "fig5_delta_by_bigram_frequency")]


def fig6_knockout(paths: list[str], out: Path):
    data = {}
    for p in paths:
        d = json.loads(Path(p).read_text())
        data[run_name(p, d)] = d
    runs = [r for r in ("cand_s1337", "cand_s1338", "ablation_s1337") if r in data]
    pattern = next(iter(data.values()))["attention_pattern"]
    n = len(pattern)
    fig, ax = plt.subplots(figsize=(11, 4.6))
    width = 0.8 / len(runs)
    xs = np.arange(n)
    rows = []
    for k, r in enumerate(runs):
        inc = data[r]["ce_increase"]
        vals = np.array([inc[f"layer_{l:02d}"] for l in range(n)], float)
        ax.bar(xs - 0.4 + width * (k + 0.5), vals, width=width * 0.9, color=RUNS[r]["color"],
               edgecolor="white", linewidth=1,
               label=f"{RUNS[r]['label']} (all layers zeroed: +{inc['all']:.4f})")
        rows += [{"run": r, "layer": l, "type": pattern[l], "ce_increase": float(vals[l]),
                  "ce_increase_all_layers": inc["all"], "ce_none": data[r]["ce"]["none"]} for l in range(n)]
    ax.axhline(0, color="#4d4d4d", linewidth=1.2)
    ax.set_xticks(xs, [f"{l}\n{pattern[l]}" for l in range(n)])
    style_axes(ax)
    ax.set_xlabel("layer (G = global NoPE attention, L = local RoPE attention)")
    ax.set_ylabel("CE increase when the layer's\nstatic bigram PLE is zeroed (nats)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Figure 6. Knock-out of the static bigram PLE channels, one layer at a time "
                 "(evaluation only)", fontsize=10.5, color=TEXT, loc="left")
    fig.tight_layout()
    pd.DataFrame(rows).to_csv(out / "fig6_knockout_data.csv", index=False)
    return [out / "fig6_knockout_data.csv", *save(fig, out, "fig6_knockout_per_layer")]


def fig7_train_loss(paths: list[str], out: Path):
    """Training objective (sampled softmax until decay) vs tokens, one panel per candidate count."""
    data = {}
    for p in paths:
        name = Path(p).name
        run = "control" if "control" in name else next(r for r in RUNS if r != "control" and r in name)
        rows = [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
        data[run] = pd.DataFrame([r for r in rows if r.get("event") == "train"])
    seg = sorted({(int(a), int(b)) for d in data.values() for a, b in zip(d.candidate_min, d.candidate_max)})
    fig, axes = plt.subplots(1, len(seg), figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.5, 0.6, 1.4]})
    rows_out = []
    for ax, (cmin, cmax) in zip(axes, seg):
        for run, s in RUNS.items():
            if run not in data:
                continue
            d = data[run][(data[run].candidate_min == cmin) & (data[run].candidate_max == cmax)]
            ax.plot(d.tokens / 1e9, d.loss, color=s["color"], linestyle=s["ls"], linewidth=1.2,
                    label=s["label"] + (" (supplied)" if run == "control" else ""))
            rows_out.append({"run": run, "candidates": cmax, "tokens_first": int(d.tokens.min()),
                             "tokens_last": int(d.tokens.max()), "log_points": len(d),
                             "loss_first": float(d.loss.iloc[0]), "loss_last": float(d.loss.iloc[-1])})
        style_axes(ax)
        lo, hi = ax.get_xlim()
        for x, name in ((MIX_START, "data mix (1.5B)"), (DECAY_START, "decay (2.1B)")):
            if lo <= x / 1e9 <= hi:
                ax.axvline(x / 1e9, color="#8c8c8c", linewidth=1, linestyle=":")
                ax.text(x / 1e9 + 0.01, 0.98, name, transform=ax.get_xaxis_transform(), va="top",
                        fontsize=8, color=TEXT2, bbox=dict(facecolor="white", edgecolor="none", pad=1))
        title = ("full softmax (32,768 candidates)" if cmax == 32768 else f"sampled softmax, {cmax:,} candidates")
        ax.set_title(title, fontsize=9.5, color=TEXT, loc="left")
        ax.set_xlabel("training tokens (billions)")
    axes[0].set_ylabel("training objective (nats, logged every 10 updates)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8.5, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Figure 7. Training objective vs training tokens, split by softmax candidate count. "
                 "Diagnostic only: before 2.1B tokens it is a sampled-softmax loss,\nnot comparable across "
                 "panels and not the comparison metric (that is the full-vocabulary validation CE of figures 1-2).",
                 fontsize=10, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    pd.DataFrame(rows_out).to_csv(out / "fig7_train_loss_segments.csv", index=False)
    return [out / "fig7_train_loss_segments.csv", *save(fig, out, "fig7_train_objective_vs_tokens")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--curves", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--bins", nargs="*", default=[])
    ap.add_argument("--knockout", nargs="*", default=[])
    ap.add_argument("--metrics", nargs="*", default=[], help="*.metrics.jsonl of the control and the runs (figure 7)")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})

    curves = pd.read_csv(a.curves)
    assert len(curves) == 74, f"expected 74 validations, got {len(curves)}"
    bench = pd.read_csv(a.bench)
    made = fig1_ce(curves, out) + fig2_delta(curves, out) + bench_table(bench, out) + cost_table(out)
    if a.bins:
        made += fig5_bins(a.bins, out)
    if a.knockout:
        made += fig6_knockout(a.knockout, out)
    if a.metrics:
        made += fig7_train_loss(a.metrics, out)
    for p in made:
        print(p)


if __name__ == "__main__":
    main()
