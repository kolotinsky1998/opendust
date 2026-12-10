"""Plot substep and endpoint forces for every grain from a completed chain run."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--block-steps", type=int, default=64)
    args = parser.parse_args()
    with (args.directory / "chain_substep_summary.csv").open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if int(r["block_steps"]) == args.block_steps]
    if not rows:
        parser.error("no summary for the requested block size")
    fig, axes = plt.subplots(3, 2, figsize=(10, 8), sharex=True, layout="constrained")
    for j, (force, column) in enumerate((("ion", "Ионная"), ("total", "Суммарная"))):
        for i, (component, label) in enumerate((("tangential", "Тангенциальная"),
                                                 ("radial", "Радиальная"),
                                                 ("vertical", "Вертикальная"))):
            ax = axes[i, j]
            data = [r for r in rows if r["force"] == force and r["component"] == component]
            ids = [int(r["particle_id"]) for r in data]
            for method, legend, offset, color in (
                ("endpoint", "В конце шага", -0.09, "#b55233"),
                ("substep", "По подшагам", 0.09, "#087e83"),
            ):
                ax.errorbar([n + offset for n in ids],
                            [float(r[f"{method}_mean_N"]) * 1e15 for r in data],
                            yerr=[float(r[f"{method}_sem_N"]) * 1e15 for r in data],
                            fmt="o", ms=4, capsize=2, label=legend, color=color)
            ax.axhline(0, lw=0.7, color="gray")
            ax.set_xticks(ids)
            if i == 0:
                ax.set_title(f"{column} сила")
            if j == 0:
                ax.set_ylabel(f"{label}, фН")
            if i == 2:
                ax.set_xlabel("Номер пылинки")
    axes[0, 0].legend(frameon=False, fontsize=8)
    path = args.directory / f"chain_forces_block_{args.block_steps}.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    main()
