#!/usr/bin/env python3
"""Postprocess the updated-force synchronous batch optimization."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def save(figure: plt.Figure, output: Path, stem: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    figure.savefig(output / f"{stem}.png", dpi=220, bbox_inches="tight")
    figure.savefig(output / f"{stem}.pdf", bbox_inches="tight")
    plt.close(figure)


def _number(row: dict[str, str], name: str, default: float = np.nan) -> float:
    value = row.get(name, "")
    return default if value == "" else float(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=HERE / "updated_forces_batch_optimization_config.json"
    )
    args = parser.parse_args()
    raw = json.loads(args.config.read_text(encoding="utf-8"))
    output_dir = Path(raw["output_dir"])
    if not output_dir.is_absolute():
        output_dir = (args.config.resolve().parent / output_dir).resolve()
    rows = read_rows(output_dir / "evaluations.csv")
    if not rows:
        raise RuntimeError("evaluations.csv contains no completed evaluations")
    rows.sort(key=lambda row: int(row["evaluation_index"]))
    figures = output_dir / "figures"
    indices = np.asarray([int(row["evaluation_index"]) for row in rows])
    objective = np.asarray([_number(row, "objective") for row in rows])
    objective_std = np.asarray([_number(row, "objective_std") for row in rows])
    converged = np.asarray([row.get("field_converged", "").lower() == "true" for row in rows])

    figure, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    axes[0, 0].errorbar(indices, objective, yerr=objective_std, fmt="o", capsize=2, alpha=0.8)
    axes[0, 0].plot(indices, np.minimum.accumulate(objective), "k-", label="best J")
    axes[0, 0].scatter(indices[~converged], objective[~converged], marker="x", s=65, color="tab:red", label="field not converged")
    axes[0, 0].set(xlabel="evaluation", ylabel="combined objective J", yscale="log")
    axes[0, 0].legend()
    for name, label in (("tangential_component", r"$J_\varphi$"), ("normal_component", r"$J_r$"), ("vertical_component", r"$J_z$")):
        axes[0, 1].plot(indices, [_number(row, name) for row in rows], "o-", ms=3, label=label)
    axes[0, 1].set(xlabel="evaluation", ylabel="objective component", yscale="log")
    axes[0, 1].legend()
    scatter = axes[1, 0].scatter(
        [_number(row, "electron_temperature_eV") for row in rows],
        [_number(row, "reference_density_m3") for row in rows],
        c=objective,
        s=45,
        cmap="viridis_r",
    )
    axes[1, 0].set(xlabel=r"$T_e$ [eV]", ylabel=r"$n_0$ [m$^{-3}$]", yscale="log")
    figure.colorbar(scatter, ax=axes[1, 0], label="J")
    axes[1, 1].scatter(
        [_number(row, "electron_sticking_probability") for row in rows],
        [_number(row, "vertical_rms_over_weight") * 100 for row in rows],
        c=objective,
        s=45,
        cmap="viridis_r",
    )
    axes[1, 1].set(xlabel=r"electron sticking $s_e$", ylabel=r"vertical RMS [% of $m_dg$]")
    for axis in axes.flat:
        axis.grid(alpha=0.25)
    save(figure, figures, "01_optimization_history")

    best = min(rows, key=lambda row: _number(row, "objective"))
    evaluation_dir = output_dir / "evaluations" / best["case_name"]
    force_rows = read_rows(evaluation_dir / "force_comparison.csv")
    particle = np.asarray([int(row["particle_id"]) for row in force_rows])
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    axes[0].errorbar(particle, [_number(row, "experimental_tangential_N") * 1e12 for row in force_rows], yerr=[_number(row, "experimental_tangential_sigma_N") * 1e12 for row in force_rows], fmt="o", capsize=3, label="experiment")
    axes[0].errorbar(particle, [_number(row, "simulated_tangential_N") * 1e12 for row in force_rows], yerr=[_number(row, "simulated_tangential_sem_N") * 1e12 for row in force_rows], fmt="s", capsize=3, label="simulation")
    axes[0].set(title="Tangential force", xlabel="particle", ylabel="force [pN]")
    axes[1].errorbar(particle, [_number(row, "experimental_normal_N") * 1e12 for row in force_rows], yerr=[_number(row, "experimental_normal_sigma_N") * 1e12 for row in force_rows], fmt="o", capsize=3, label="experiment")
    axes[1].errorbar(particle, [_number(row, "corrected_normal_N") * 1e12 for row in force_rows], yerr=[_number(row, "corrected_normal_sem_N") * 1e12 for row in force_rows], fmt="s", capsize=3, label="simulation + radial field")
    axes[1].set(title="Normal force", xlabel="particle", ylabel="force [pN]")
    axes[2].errorbar(particle, [_number(row, "mean_vertical_force_N") * 1e12 for row in force_rows], yerr=[_number(row, "vertical_force_sem_N") * 1e12 for row in force_rows], fmt="o", capsize=3)
    axes[2].axhline(0.0, color="black", lw=0.8)
    axes[2].set(title="Vertical balance", xlabel="particle", ylabel="total force [pN]")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    save(figure, figures, "02_best_force_comparison")

    manifest = json.loads((evaluation_dir / "evaluation_manifest.json").read_text(encoding="utf-8"))
    prefix = evaluation_dir / manifest["final_stage_prefix"]
    metadata = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
    with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as data:
        z_particles = np.asarray(data["simulation_positions_m"])[:, 2]
        required = np.asarray(data["required_field_sim_V_m"])
        applied = np.asarray(data["input_field_sim_V_m"])
    field = metadata["field"]
    z_min = float(metadata["quadratic_z_min_m"])
    z_max = float(metadata["quadratic_z_max_m"])
    z = np.linspace(z_min, z_max, 400)
    values = field["E0_V_m"] + field["alpha_V_m2"] * z + field["beta_V_m3"] * z**2
    beta = float(field["beta_V_m3"])
    vertex = np.inf if beta == 0 else -float(field["alpha_V_m2"]) / (2.0 * beta)
    figure, axis = plt.subplots(figsize=(8.5, 5.2), constrained_layout=True)
    axis.plot(z * 1e3, values, label="applied quadratic field")
    axis.errorbar(z_particles * 1e3, required, fmt="o", label=r"required $E_i^{req}$")
    axis.plot(z_particles * 1e3, applied, "s", label="field at particles")
    axis.axvline(z_max * 1e3, color="tab:gray", ls="--", label="active-zone end")
    if np.isfinite(vertex) and vertex <= z_max + 0.01:
        axis.axvline(vertex * 1e3, color="tab:red", ls=":", label="parabola vertex")
    axis.set(xlabel="z [mm]", ylabel="electric field [V/m]", title=f"Best evaluation {best['evaluation_index']}; converged={best.get('field_converged')}")
    axis.grid(alpha=0.25)
    axis.legend()
    save(figure, figures, "03_best_vertical_field")

    validation_path = output_dir / "validation_results.json"
    if validation_path.is_file():
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
        if validation:
            figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
            labels = [str(item["source_evaluation_index"]) for item in validation]
            source_values = [
                _number(
                    next(row for row in rows if row["evaluation_index"] == label),
                    "objective",
                )
                for label in labels
            ]
            repeat_values = [float(item["objective"]) for item in validation]
            combined_values = [float(item["combined_objective"]) for item in validation]
            x = np.arange(len(labels))
            width = 0.25
            axes[0].bar(x - width, source_values, width, label="original")
            axes[0].bar(x, repeat_values, width, label="independent repeat")
            axes[0].bar(x + width, combined_values, width, label="combined")
            axes[0].set(xticks=x, xticklabels=labels, xlabel="source evaluation", ylabel="J", title="Independent validation")
            axes[0].legend()
            axes[1].scatter(
                [float(item["vertical_rms_over_weight"]) * 100 for item in validation],
                combined_values,
                c=[bool(item.get("field_converged")) for item in validation],
                cmap="coolwarm_r",
                s=80,
            )
            for label, item, combined in zip(labels, validation, combined_values):
                axes[1].annotate(
                    label,
                    (float(item["vertical_rms_over_weight"]) * 100, combined),
                    xytext=(4, 3),
                    textcoords="offset points",
                )
            axes[1].set(xlabel=r"repeat vertical RMS [% of $m_dg$]", ylabel="combined J", title="Validation quality")
            for axis in axes:
                axis.grid(alpha=0.25)
            save(figure, figures, "04_independent_validation")

    summary = {
        "best_evaluation": int(best["evaluation_index"]),
        "objective": _number(best, "objective"),
        "field_converged": best.get("field_converged", "").lower() == "true",
        "electron_temperature_eV": _number(best, "electron_temperature_eV"),
        "reference_density_m3": _number(best, "reference_density_m3"),
        "electron_sticking_probability": _number(best, "electron_sticking_probability"),
    }
    (figures / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
