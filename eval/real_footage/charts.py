"""Step 5: the result charts (docs/images/results/*.png), drawn from results.json and the GPU test."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
OUT = ROOT / "docs" / "images" / "results"
for f in Path("/usr/share/fonts/opentype/inter").glob("Inter-*.otf"):
    fm.fontManager.addfont(str(f))
SURFACE, INK, INK2, GRID = "#141a22", "#efefef", "#9c9c9c", "#2a323d"
BLUE, ORANGE, AMBER = "#338ced", "#e76624", "#f5b301"
plt.rcParams.update({"font.family": "Inter", "font.size": 15, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "figure.facecolor": SURFACE,
                     "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})


def frame(title, subtitle):
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    fig.text(0.06, 0.91, title, fontsize=30, fontweight="bold", color=INK)
    fig.text(0.06, 0.855, subtitle, fontsize=17, color=INK2)
    ax = fig.add_axes([0.08, 0.14, 0.86, 0.62])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    return fig, ax


def main():
    r = json.loads((HERE / "results.json").read_text())
    names = ["instant", "wait 1 s", "wait 2 s", "wait 3 s (shipped)", "wait 5 s"]
    labels = ["Alert at once", "Wait 1 s", "Wait 2 s", "Wait 3 s\n(shipped)", "Wait 5 s"]
    prec = [100 * r[n]["ppe"]["precision"] for n in names]
    rec = [100 * r[n]["ppe"]["recall"] for n in names]
    fa = [r[n]["false_alarms_per_camera_hour"] for n in names]
    x = list(range(len(names)))
    mins = r[names[3]]["minutes"]

    fig, ax = frame("How long to wait before alerting",
                    f"Helmet and vest alerts on {mins:.1f} min of real construction footage, 261 hand-labelled workers")
    ax.plot(x, rec, color=ORANGE, lw=3, marker="o", ms=10, zorder=3)
    ax.plot(x, prec, color=BLUE, lw=3, marker="o", ms=10, zorder=3)
    for i in x:                                   # the higher line's label above it, the lower one's below
        hi_r = rec[i] >= prec[i]
        ax.annotate(f"{rec[i]:.0f}%", (i, rec[i]), xytext=(0, 14 if hi_r else -26), textcoords="offset points",
                    ha="center", color=INK)
        ax.annotate(f"{prec[i]:.0f}%", (i, prec[i]), xytext=(0, -26 if hi_r else 14), textcoords="offset points",
                    ha="center", color=INK)
    ax.text(-0.25, rec[0] + 7, "Recall: violations caught", color=ORANGE, fontsize=16, fontweight="bold")
    ax.text(-0.25, prec[0] - 10, "Precision: alerts that were right", color=BLUE, fontsize=16, fontweight="bold")
    ax.axvspan(2.6, 3.4, color="#ffffff", alpha=0.05, zorder=0)
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.4, 4.4)
    ax.set_ylim(30, 100)
    ax.set_yticks([40, 60, 80, 100], ["40%", "60%", "80%", "100%"])
    fig.savefig(OUT / "wait_tradeoff.png")
    plt.close(fig)

    fig, ax = frame("Waiting cuts false alarms by "
                    f"{100 * (1 - fa[3] / fa[0]):.0f}%",
                    "False alarms per camera per hour (helmet, vest and fall alerts), same footage and labels")
    cols = [GRID if i != 3 else AMBER for i in x]
    bars = ax.bar(x, fa, color=cols, width=0.62, zorder=3)
    for b, v in zip(bars, fa):
        ax.text(b.get_x() + b.get_width() / 2, v + 25, f"{v:,.0f}", ha="center", color=INK, fontsize=17)
    ax.set_xticks(x, labels)
    ax.set_yticks([])
    ax.spines["bottom"].set_color(GRID)
    fig.savefig(OUT / "false_alarms.png")
    plt.close(fig)

    old = r["fall: torso only (old)"]["fall"]["alerts"]
    new = r["wait 3 s (shipped)"]["fall"]["alerts"]
    fig, ax = frame("Crouching is not a fall",
                    "False fall alerts on the same footage: torso angle only vs torso angle + hip height")
    bars = ax.bar([0, 1], [old, new], color=[GRID, AMBER], width=0.5, zorder=3)
    for b, v in zip(bars, [old, new]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.15, str(v), ha="center", color=INK, fontsize=28, fontweight="bold")
    ax.set_xticks([0, 1], ["Before: torso tilted = down", "After: torso tilted AND hips near the ground"])
    ax.set_yticks([])
    ax.set_ylim(0, old * 1.25)
    ax.spines["bottom"].set_color(GRID)
    fig.savefig(OUT / "falls.png")
    plt.close(fig)

    g = json.loads((ROOT / "eval" / "gpu" / "rtx3050_bench.json").read_text())
    g0 = json.loads((ROOT / "eval" / "gpu" / "rtx3050_bench_before_trt_fix.json").read_text())
    busy, light = "12 workers (concrete pour)", "2 workers (brickwork)"
    rows = [("12 workers, TensorRT, before the fix", g0["pipeline"][f"{busy}|tensorrt"]["frame_ms"], GRID),
            ("12 workers, CUDA", g["pipeline"][f"{busy}|cuda"]["frame_ms"], BLUE),
            ("12 workers, TensorRT", g["pipeline"][f"{busy}|tensorrt"]["frame_ms"], AMBER),
            ("2 workers, CUDA", g["pipeline"][f"{light}|cuda"]["frame_ms"], BLUE),
            ("2 workers, TensorRT", g["pipeline"][f"{light}|tensorrt"]["frame_ms"], AMBER)]
    fig, ax = frame("Full pipeline on a laptop RTX 3050",
                    "Milliseconds per frame: detection, tracking, pose, blurring, rules and clips (lower is faster)")
    ax.grid(False)
    y = list(range(len(rows)))[::-1]
    cap = 260
    for yi, (lab, ms, c) in zip(y, rows):
        ax.barh(yi, min(ms, cap), color=c, height=0.6, zorder=3)
        txt = f"{ms:,.0f} ms" + ("" if ms > cap else f"  ({1000 / ms:.0f} fps)")
        txt += "  (bar cut off)" if ms > cap else ""
        ax.text(min(ms, cap) + 4, yi, txt, va="center", color=INK, fontsize=17)
        ax.text(-4, yi, lab, va="center", ha="right", color=INK, fontsize=16)
    ax.set_xlim(0, cap + 110)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines["bottom"].set_visible(False)
    fig.subplots_adjust(left=0.36)
    ax.set_position([0.40, 0.12, 0.56, 0.64])
    fig.savefig(OUT / "gpu_speed.png")
    plt.close(fig)
    print("charts in", OUT)


if __name__ == "__main__":
    main()
