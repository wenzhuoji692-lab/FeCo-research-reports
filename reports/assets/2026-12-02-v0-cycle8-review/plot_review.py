"""Recreate the figure and check the review statistics from the distributed CSVs."""
import csv
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def rows(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    cycles = rows("cycles.csv")
    intervals = rows("intervals.csv")
    events = rows("events.csv")
    changes = rows("comparisons.csv")
    seeds = ["913731", "923731", "933731"]
    grids = ["20fs", "1fs_window", "all_recorded"]
    fine_events = [r for r in events if int(r["cycle"]) >= 6]
    counts = Counter(r["grid"] for r in fine_events)
    assert [counts[g] for g in grids] == [30, 106, 218]
    centers = {(r["seed"], int(r["cycle"]), r["branch"], r["grid"]): float(r["center_T"])
               for r in intervals}
    shifts = [1000 * abs(centers[s, c, b, grids[0]] - centers[s, c, b, grids[-1]])
              for s in seeds for c in range(6, 9) for b in ("up", "down")]
    for grid in (grids[0], grids[-1]):
        adjacent = [abs(float(r["center_shift_mT"])) for r in changes
                    if r["grid"] == grid and int(r["cycle2"]) in (7, 8)]
        assert len(adjacent) == 12 and sum(v > 50 for v in adjacent) == 7
    assert round(max(shifts), 5) == 0.09887

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), constrained_layout=True)
    area, up, down, roots = axes.flat
    for seed, color, marker in zip(seeds, ["#175a83", "#a84e24", "#387546"], ["o", "s", "^"]):
        series = sorted((r for r in cycles if r["seed"] == seed), key=lambda r: int(r["cycle"]))
        x = [int(r["cycle"]) for r in series]
        assert x == list(range(1, 9))
        style = dict(color=color, marker=marker, markersize=4, linewidth=1.5, label=seed)
        area.plot(x, [float(r["area"]) / 1000 for r in series], **style)
        for ax, branch in [(up, "up"), (down, "down")]:
            ax.plot(x, [centers[seed, c, branch, grids[0]] for c in x], **style)
    for ax in (area, up, down):
        ax.axvline(5.5, linestyle=":", color="#777777", linewidth=1)
        ax.set(xticks=range(1, 9), xlabel="Cycle")
    area.set(title="Loop area", ylabel=r"$10^3\,\mu_B\,\mathrm{T}$")
    area.legend(fontsize=8, ncol=3, loc="lower center")
    area.margins(y=0.32)
    up.set(title="Rising branch", ylabel="Crossing interval center (T)")
    down.set(title="Falling branch", ylabel="Crossing interval center (T)")
    bars = roots.bar(["20 fs", "1 fs", "0.2 fs"], [counts[g] for g in grids], color="#477384", width=0.6)
    roots.bar_label(bars, padding=3)
    roots.set(title="Detected crossings in cycles 6 to 8", ylabel="Count across 18 branches",
              xlabel="Sampling interval at reversal", ylim=(0, 250))
    for ax in axes.flat:
        ax.grid(axis="y", alpha=0.20)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(HERE / "v0-cycle8-review.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
