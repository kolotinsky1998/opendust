#!/usr/bin/env python3
"""Compare final-stage axial force balance across completed BO evaluations."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def field_values(field: dict, z: np.ndarray) -> np.ndarray:
    clipped = np.clip(z, field["z_min_m"], field["z_max_m"])
    return field["E0_V_m"] + field["alpha_V_m2"] * clipped + field["beta_V_m3"] * clipped**2


def save(fig: plt.Figure, output: Path, name: str) -> None:
    fig.savefig(output / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluations", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.evaluations.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})

    rows = []
    for directory in sorted(root.glob("evaluation_*")):
        objective = json.loads((directory / "objective.json").read_text(encoding="utf-8"))
        metadata = json.loads((directory / "stage_06_quadratic.json").read_text(encoding="utf-8"))
        with np.load(directory / "stage_06_quadratic.npz", allow_pickle=False) as archive:
            arrays = {name: np.asarray(archive[name]) for name in archive.files}
        imbalance = arrays["normalized_force_imbalance"]
        rows.append({"index": int(objective["evaluation_index"]), "temperature": float(objective["electron_temperature_eV"]), "density": float(objective["reference_density_m3"]), "objective": float(objective["objective"]), "objective_std": float(objective["objective_std"]), "rms": 100 * float(np.sqrt(np.mean(imbalance**2))), "maximum": 100 * float(np.max(np.abs(imbalance))), "field_change": 100 * float(objective["final_relative_field_change"]), "directory": directory, "metadata": metadata, "arrays": arrays})
    rows.sort(key=lambda row: row["index"])
    by_index = {row["index"]: row for row in rows}
    best = min(rows, key=lambda row: row["rms"])

    pareto = []
    for row in rows:
        dominated = any(other["rms"] <= row["rms"] and other["objective"] <= row["objective"] and (other["rms"] < row["rms"] or other["objective"] < row["objective"]) for other in rows)
        if not dominated:
            pareto.append(row)
    pareto.sort(key=lambda row: row["rms"])

    # Global comparison.
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), constrained_layout=True)
    scatter = axes[0, 0].scatter([r["temperature"] for r in rows], [r["density"] for r in rows], c=[r["rms"] for r in rows], cmap="viridis_r", s=65)
    for row in rows:
        axes[0, 0].annotate(str(row["index"]), (row["temperature"], row["density"]), xytext=(4, 3), textcoords="offset points", fontsize=7)
    axes[0, 0].scatter(best["temperature"], best["density"], marker="*", s=230, facecolors="none", edgecolors="red", linewidths=1.8, label=f"best vertical: #{best['index']}")
    axes[0, 0].set(xlabel=r"$T_e$ [eV]", ylabel=r"$n_0$ [m$^{-3}$]", yscale="log", title="Final axial-balance RMS across plasma parameters")
    axes[0, 0].legend()
    fig.colorbar(scatter, ax=axes[0, 0], label="RMS imbalance [% of mg]")

    leading = sorted(rows, key=lambda row: row["rms"])[:10]
    labels = [f"#{r['index']}\n{r['temperature']:.2f} eV\n{r['density']:.1e}" for r in leading]
    axes[0, 1].bar(np.arange(len(leading)), [r["rms"] for r in leading], label="RMS")
    axes[0, 1].plot(np.arange(len(leading)), [r["maximum"] for r in leading], "o--", color="tab:red", label="maximum |residual|")
    axes[0, 1].set(xlabel="evaluation / plasma parameters", ylabel="imbalance [% of mg]", title="Ten best vertical-balance evaluations", xticks=np.arange(len(leading)), xticklabels=labels)
    axes[0, 1].legend()

    axes[1, 0].scatter([r["rms"] for r in rows], [r["objective"] for r in rows], color="0.55", s=45, label="evaluations")
    axes[1, 0].plot([r["rms"] for r in pareto], [r["objective"] for r in pareto], "o-", color="tab:blue", label="Pareto frontier")
    for row in pareto:
        axes[1, 0].annotate(f"#{row['index']}", (row["rms"], row["objective"]), xytext=(5, 4), textcoords="offset points")
    axes[1, 0].set(xlabel="axial-balance RMS [% of mg]", ylabel="transverse-force objective J", title="Trade-off: vertical balance versus experimental-force fit", yscale="log")
    axes[1, 0].legend()

    indices = [r["index"] for r in rows]
    axes[1, 1].plot(indices, [r["rms"] for r in rows], "o-", label="RMS imbalance")
    axes[1, 1].plot(indices, [r["maximum"] for r in rows], "s--", label="maximum imbalance")
    axes[1, 1].axhline(5, color="black", ls=":", lw=1, label="5% guide")
    axes[1, 1].set(xlabel="evaluation index", ylabel="imbalance [% of mg]", title="Vertical balance by BO evaluation")
    axes[1, 1].legend()
    save(fig, output, "11_vertical_balance_across_plasma")

    # Detailed comparison of the pure winner, practical compromise, and BO winner.
    selected_indices = [8, 24, 25]
    selected = [by_index[index] for index in selected_indices]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    winner = by_index[8]
    meta, arr = winner["metadata"], winner["arrays"]
    z_grid = np.linspace(-0.5 * meta["height_m"], 0.5 * meta["height_m"], 900)
    dust_z = arr["simulation_positions_m"][:, 2]
    axes[0, 0].plot(z_grid * 1e3, field_values(meta["field"], z_grid) / 1e3, label="field used in stage 6")
    axes[0, 0].plot(z_grid * 1e3, field_values(meta["next_simulation_field"], z_grid) / 1e3, "--", label="next fitted field")
    axes[0, 0].plot(dust_z * 1e3, arr["required_field_sim_V_m"] / 1e3, "o", label="required at particles")
    axes[0, 0].plot(dust_z * 1e3, arr["input_field_sim_V_m"] / 1e3, "x", label="applied at particles")
    axes[0, 0].set(xlabel="z [mm]", ylabel="E [kV/m]", title="Evaluation 8: applied and force-balance fields")
    axes[0, 0].legend(fontsize=8)

    particle = arr["particle_ids"].astype(int)
    for row in selected:
        axes[0, 1].plot(particle, row["arrays"]["normalized_force_imbalance"] * 100, "o-", label=f"#{row['index']}: {row['temperature']:.2f} eV, {row['density']:.2e}")
    axes[0, 1].axhline(0, color="black", lw=0.8)
    axes[0, 1].axhspan(-5, 5, color="tab:green", alpha=0.1)
    axes[0, 1].set(xlabel="particle", ylabel="axial imbalance [% of mg]", title="Per-particle vertical-balance residual", xticks=particle)
    axes[0, 1].legend(fontsize=8)

    axes[1, 0].errorbar(particle, arr["mean_total_force_N"][:, 2] * 1e12, yerr=1.96 * arr["sem_total_force_N"][:, 2] * 1e12, fmt="o-", capsize=3)
    axes[1, 0].axhline(0, color="black", lw=0.8)
    axes[1, 0].set(xlabel="particle", ylabel=r"total $F_z$ [pN]", title="Evaluation 8 total vertical force (95% CI)", xticks=particle)

    for row in selected:
        stage_rms = []
        for iteration in range(1, 7):
            kind = "constant" if iteration == 1 else "quadratic"
            with np.load(row["directory"] / f"stage_{iteration:02d}_{kind}.npz", allow_pickle=False) as archive:
                stage_rms.append(100 * float(np.sqrt(np.mean(archive["normalized_force_imbalance"]**2))))
        axes[1, 1].plot(range(1, 7), stage_rms, "o-", label=f"evaluation {row['index']}")
    axes[1, 1].axhline(5, color="black", ls=":", lw=1)
    axes[1, 1].set(xlabel="inner field stage", ylabel="RMS imbalance [% of mg]", title="Convergence of vertical balance", xticks=range(1, 7), yscale="log")
    axes[1, 1].legend()
    save(fig, output, "12_best_vertical_balance_detail")

    table_rows = []
    for row in sorted(rows, key=lambda item: item["rms"]):
        table_rows.append({"evaluation_index": row["index"], "electron_temperature_eV": row["temperature"], "reference_density_m3": row["density"], "axial_imbalance_rms_percent_mg": row["rms"], "axial_imbalance_max_percent_mg": row["maximum"], "final_field_change_percent": row["field_change"], "transverse_objective": row["objective"], "transverse_objective_std": row["objective_std"], "pareto_optimal": row in pareto})
    with (output / "vertical_balance_ranking.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table_rows[0]))
        writer.writeheader()
        writer.writerows(table_rows)
    print(f"Best vertical balance: evaluation {best['index']}, RMS={best['rms']:.4f}% of mg")


if __name__ == "__main__":
    main()
