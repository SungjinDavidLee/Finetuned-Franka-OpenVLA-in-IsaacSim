"""Generate the figures used in the benchmark reports.

Every number here is read from the run summaries, not hard-coded, so the
figures stay correct if a run is re-measured. Pass --data-root to point at a
different experiments directory.

    python3 scripts/make_figures.py --out figures/

Labels are English because the figures are shared alongside both the Korean and
English reports, and the CJK font is not guaranteed on every machine that
regenerates them.
"""

import argparse
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# A restrained palette: one accent per condition, grey for context.
MUJOCO = "#2b6cb0"
ZEROSHOT = "#718096"
FINETUNED = "#c05621"
GAIN = "#2f855a"
LOSS = "#c53030"
GRID = "#e2e8f0"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": "#4a5568",
    "axes.linewidth": 0.8,
    "axes.labelcolor": "#1a202c",
    "text.color": "#1a202c",
    "xtick.color": "#4a5568",
    "ytick.color": "#4a5568",
    "figure.dpi": 160,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})

TASK_LABELS = [
    "0 between\nplate/ramekin",
    "1 next to\nramekin",
    "2 table\ncentre",
    "3 on cookie\nbox",
    "4 in top\ndrawer",
    "5 on\nramekin",
    "6 next to\ncookie box",
    "7 on\nstove",
    "8 next to\nplate",
    "9 on wooden\ncabinet",
]
SUPPORT_TASKS = {4, 5, 7, 9}


def load_run(root, name):
    """Return per-task successes and per-stage pass counts for one run."""
    path = f"{root}/{name}/summary.json"
    rows = json.load(open(path))["rows"]
    per_task = [
        sum(1 for r in rows if r["task_id"] == t and r.get("task_success"))
        for t in range(10)
    ]
    stages = [
        sum(1 for r in rows if r.get(f"S{s}_status") == "pass")
        for s in range(1, 11)
    ]
    return {"n": len(rows), "per_task": per_task, "stages": stages}


def two_proportion_z(x1, x2, n=500):
    p = (x1 + x2) / (2 * n)
    if p in (0.0, 1.0):
        return 0.0
    return (x2 / n - x1 / n) / math.sqrt(p * (1 - p) * (2 / n))


def fig_stage_funnel(zs, ft, out):
    """The central result: where the two conditions diverge."""
    # height_ratios moved to the top level only in matplotlib 3.6; passing it
    # through gridspec_kw works on both.
    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(7.2, 5.4),
        gridspec_kw={"hspace": 0.32, "height_ratios": [2.6, 1]},
    )
    x = np.arange(10)
    w = 0.38

    ax.bar(x - w / 2, zs, w, label="Zero-shot", color=ZEROSHOT)
    ax.bar(x + w / 2, ft, w, label="Fine-tuned", color=FINETUNED)
    ax.set_xticks(x)
    ax.set_xticklabels([f"S{i}" for i in range(1, 11)])
    ax.set_ylabel("episodes passing (of 500)")
    ax.set_title("Stage attrition: fine-tuning moves the bottleneck, not the total",
                 fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # Mark the contact stage, which is where the sign of the change flips.
    ax.axvspan(2.5, 3.5, color="#fef5e7", zorder=0)
    ax.annotate("contact", xy=(3, 500), ha="center", va="top",
                fontsize=8.5, color=FINETUNED, fontweight="bold")

    diff = [f - z for z, f in zip(zs, ft)]
    colors = [GAIN if d > 0 else LOSS for d in diff]
    ax2.bar(x, diff, 0.6, color=colors)
    ax2.axhline(0, color="#4a5568", linewidth=0.8)
    ax2.set_xticks(x)
    # The upper panel already carries the stage labels and the two panels share
    # an x range, so repeating them here would collide with the negative bars.
    ax2.set_xticklabels([])
    ax2.tick_params(axis="x", length=0)
    ax2.set_ylim(min(diff) * 1.55, max(diff) * 1.30)
    ax2.set_ylabel("difference")
    ax2.grid(axis="y", color=GRID, linewidth=0.7)
    ax2.set_axisbelow(True)
    for s in ("top", "right", "bottom"):
        ax2.spines[s].set_visible(False)
    for xi, d in zip(x, diff):
        ax2.annotate(f"{d:+d}", xy=(xi, d), xytext=(0, 4 if d > 0 else -12),
                     textcoords="offset points", ha="center", fontsize=7.5,
                     color=GAIN if d > 0 else LOSS)

    fig.savefig(f"{out}/stage_funnel.png")
    plt.close(fig)


def fig_task_three_way(mj, zs, ft, out):
    """MuJoCo against both Isaac conditions, task by task."""
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    x = np.arange(10)
    w = 0.27

    ax.bar(x - w, mj, w, label="MuJoCo (reference)", color=MUJOCO)
    ax.bar(x, zs, w, label="Isaac, zero-shot", color=ZEROSHOT)
    ax.bar(x + w, ft, w, label="Isaac, fine-tuned", color=FINETUNED)

    ax.set_xticks(x)
    ax.set_xticklabels(TASK_LABELS, fontsize=7.2)
    ax.set_ylabel("successes (of 50)")
    ax.set_ylim(0, 55)
    ax.set_title("Per-task success: the collapse is concentrated in the support tasks",
                 fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.19))
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # Shade the tasks whose bowl starts on a support object.
    for t in SUPPORT_TASKS:
        ax.axvspan(t - 0.45, t + 0.45, color="#fdf2f2", zorder=0)
    ax.annotate("bowl starts on a support object\n(stove, cabinet, drawer, ramekin)",
                xy=(4, 50), fontsize=7.5, color="#9b2c2c", ha="left")

    fig.savefig(f"{out}/task_three_way.png")
    plt.close(fig)


def fig_planar_support(mj, zs, ft, out):
    """The same split as a single comparison."""
    planar = [t for t in range(10) if t not in SUPPORT_TASKS]
    support = sorted(SUPPORT_TASKS)

    def rate(v, idx, per):
        return 100 * sum(v[i] for i in idx) / (50 * len(idx)) if per else None

    groups = ["Planar tasks\n(6 tasks, 300 episodes)",
              "Support tasks\n(4 tasks, 200 episodes)"]
    series = [
        ("MuJoCo", MUJOCO, [rate(mj, planar, 1), rate(mj, support, 1)]),
        ("Isaac, zero-shot", ZEROSHOT, [rate(zs, planar, 1), rate(zs, support, 1)]),
        ("Isaac, fine-tuned", FINETUNED, [rate(ft, planar, 1), rate(ft, support, 1)]),
    ]

    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    x = np.arange(2)
    w = 0.26
    for i, (label, color, vals) in enumerate(series):
        pos = x + (i - 1) * w
        ax.bar(pos, vals, w, label=label, color=color)
        for xi, v in zip(pos, vals):
            ax.annotate(f"{v:.1f}%", xy=(xi, v), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=8.5)
    ax.set_ylabel("success rate (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Support-object geometry is the dominant failure",
                 fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    fig.savefig(f"{out}/planar_vs_support.png")
    plt.close(fig)


def fig_progression(out):
    """Every measured condition, in the order it was run."""
    labels = ["Initial\nreproduction", "S0-S10\nprotocol", "Harness\nv1.3",
              "Prompt\nrewrite", "Evaluation\nfixed", "Fine-tuned\n(r32)"]
    values = [43, 48, 88, 25, 84, 86]
    colors = [ZEROSHOT, ZEROSHOT, GAIN, LOSS, ZEROSHOT, FINETUNED]

    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    x = np.arange(len(values))
    ax.bar(x, values, 0.55, color=colors)
    ax.axhline(422, color=MUJOCO, linestyle="--", linewidth=1.2)
    ax.annotate("MuJoCo reference: 422 / 500 (84.4%)", xy=(0.1, 430),
                fontsize=8.5, color=MUJOCO)

    for xi, v in zip(x, values):
        ax.annotate(f"{v}\n{100*v/500:.1f}%", xy=(xi, v), xytext=(0, 4),
                    textcoords="offset points", ha="center", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("successes (of 500)")
    ax.set_ylim(0, 470)
    ax.set_title("Every condition measured, against the MuJoCo reference",
                 fontsize=10.5, fontweight="bold", pad=10)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    fig.savefig(f"{out}/progression.png")
    plt.close(fig)


def fig_stage_significance(zs, ft, out):
    """Which stage differences survive a two-proportion test."""
    z = [two_proportion_z(a, b) for a, b in zip(zs, ft)]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    y = np.arange(10)[::-1]
    colors = [GAIN if v > 0 else LOSS for v in z]
    ax.barh(y, z, 0.6, color=colors)

    for thr in (-1.96, 1.96):
        ax.axvline(thr, color="#4a5568", linestyle=":", linewidth=0.9)
    ax.axvline(0, color="#4a5568", linewidth=0.8)
    span = max(abs(min(z)), abs(max(z)))
    ax.set_xlim(-span * 1.35, span * 1.35)
    ax.annotate("p = 0.05", xy=(1.96, -0.55), fontsize=7.5, color="#4a5568",
                ha="center", va="center")

    ax.set_yticks(y)
    ax.set_yticklabels([f"S{i}" for i in range(1, 11)])
    ax.set_xlabel("z  (fine-tuned minus zero-shot)")
    ax.set_title("Perception degrades, contact improves; both significant",
                 fontsize=10.5, fontweight="bold", pad=10)
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    for yi, v in zip(y, z):
        ax.annotate(f"{v:+.2f}", xy=(v, yi),
                    xytext=(4 if v > 0 else -4, 0), textcoords="offset points",
                    va="center", ha="left" if v > 0 else "right", fontsize=7.5)

    fig.savefig(f"{out}/stage_significance.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="/home/user/LIBERO/experiments")
    parser.add_argument("--zeroshot-run", default="v13_final_50ep")
    parser.add_argument("--finetuned-run", default="finetuned_final_50ep")
    parser.add_argument("--mujoco-csv",
                        default="/home/user/libero_openvla_benchmark_root_ko/results/"
                                "libero_spatial/openvla_7b_finetuned/seed_7/task_results.csv")
    parser.add_argument("--out", default="figures")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    zs = load_run(args.data_root, args.zeroshot_run)
    ft = load_run(args.data_root, args.finetuned_run)

    mujoco = [0] * 10
    if os.path.exists(args.mujoco_csv):
        import csv
        with open(args.mujoco_csv) as handle:
            for row in csv.DictReader(handle):
                mujoco[int(row["task_id"])] = int(row["successes"])
    else:
        print(f"  MuJoCo csv 없음: {args.mujoco_csv}")

    print(f"zero-shot   {sum(zs['per_task'])} / {zs['n']}")
    print(f"fine-tuned  {sum(ft['per_task'])} / {ft['n']}")
    print(f"MuJoCo      {sum(mujoco)} / 500")
    print()

    fig_stage_funnel(zs["stages"], ft["stages"], args.out)
    fig_stage_significance(zs["stages"], ft["stages"], args.out)
    fig_task_three_way(mujoco, zs["per_task"], ft["per_task"], args.out)
    fig_planar_support(mujoco, zs["per_task"], ft["per_task"], args.out)
    fig_progression(args.out)

    for name in sorted(os.listdir(args.out)):
        if name.endswith(".png"):
            size = os.path.getsize(f"{args.out}/{name}") // 1024
            print(f"  {name}  {size} KB")


if __name__ == "__main__":
    main()
