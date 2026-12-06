#!/usr/bin/env python3
"""Postprocess the local constrained exponential-field optimization."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bayesian_optimization import HeteroscedasticGP, scale_parameters
from run_local_exponential_optimization import discover_local_evaluations, ranking_key
from simulation import load_config, smoke_config

HERE = Path(__file__).resolve().parent


def save(figure, output: Path, stem: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        figure.savefig(output / f"{stem}.{extension}", dpi=220)
    plt.close(figure)


def evaluation_directory(config, row):
    return config.output_dir / "evaluations" / row["case_name"]


def final_artifacts(config, row):
    directory = evaluation_directory(config, row)
    manifest = json.loads((directory / "evaluation_manifest.json").read_text())
    prefix = directory / manifest["final_stage_prefix"]
    metadata = json.loads(prefix.with_suffix(".json").read_text())
    with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as archive:
        arrays = {name: np.asarray(archive[name]) for name in archive.files}
    return metadata, arrays


def force_rows(config, row):
    path = evaluation_directory(config, row) / "force_comparison.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=HERE / "local_exponential_optimization_config.json"
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.output_dir is not None:
        config = replace(config, output_dir=args.output_dir.resolve())
    if args.smoke:
        config = smoke_config(config)
    records = discover_local_evaluations(config)
    if not records:
        raise SystemExit("no completed local exponential evaluations")
    output = config.output_dir / "figures"
    best_primary = min(records, key=lambda row: ranking_key(config, row))
    state_path = config.output_dir / "optimizer_state.json"
    state = json.loads(state_path.read_text()) if state_path.is_file() else {}
    best = state.get("selected_validation") or best_primary
    source_index = int(best.get("source_evaluation_index", best_primary["evaluation_index"]))
    best_source = next(
        (row for row in records if int(row["evaluation_index"]) == source_index),
        best_primary,
    )

    index = np.asarray([int(row["evaluation_index"]) for row in records])
    temperature = np.asarray([float(row["electron_temperature_eV"]) for row in records])
    density = np.asarray([float(row["reference_density_m3"]) for row in records])
    sticking = np.asarray([float(row["electron_sticking_probability"]) for row in records])
    horizontal = np.asarray([float(row["horizontal_component"]) for row in records])
    rms = np.asarray([float(row["vertical_rms_over_weight"]) for row in records])
    maximum = np.asarray([float(row["vertical_max_abs_over_weight"]) for row in records])
    feasible = (rms < config.vertical_rms_acceptance) & (
        maximum < config.vertical_max_acceptance
    ) & np.asarray([
        bool(row.get("field_converged", False) and row.get("tail_safe", False))
        for row in records
    ])

    figure, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    scatter = axes[0].scatter(temperature, np.log10(density), c=horizontal, cmap="viridis", s=55)
    axes[0].scatter(temperature[feasible], np.log10(density[feasible]), facecolors="none", edgecolors="red", s=130, label="feasible")
    for i, x, y in zip(index, temperature, np.log10(density)):
        axes[0].annotate(str(i), (x, y), xytext=(3, 3), textcoords="offset points", fontsize=7)
    axes[0].set(xlabel=r"$T_e$ [eV]", ylabel=r"$\log_{10}n_0$", title="Local search trajectory")
    axes[0].legend()
    figure.colorbar(scatter, ax=axes[0], label=r"$J_{xy}$")
    axes[1].scatter(sticking, horizontal, c=100 * rms, cmap="plasma")
    axes[1].set(xlabel=r"$s_e$", ylabel=r"$J_{xy}$", title="Horizontal fit")
    axes[2].plot(index, horizontal, "o-", label=r"$J_{xy}$")
    axes[2].set(xlabel="evaluation", ylabel=r"$J_{xy}$", title="Optimization history")
    save(figure, output, "local_search_trajectory")

    if len(records) >= 4:
        training = np.asarray([
            scale_parameters(
                float(row["electron_temperature_eV"]),
                float(row["reference_density_m3"]),
                config.temperature_bounds_eV,
                config.density_bounds_m3,
                float(row["electron_sticking_probability"]),
                config.electron_sticking_bounds,
            )
            for row in records
        ])
        horizontal_gp = HeteroscedasticGP().fit(
            training,
            horizontal,
            np.maximum([float(row["horizontal_variance"]) for row in records], 1e-12),
        )
        log_rms_gp = HeteroscedasticGP().fit(
            training,
            np.log(np.maximum(rms, 1e-12)),
            np.maximum(
                [float(row["vertical_rms_variance"]) for row in records], 1e-12
            ) / np.maximum(rms, 1e-12) ** 2,
        )
        log_max_gp = HeteroscedasticGP().fit(
            training,
            np.log(np.maximum(maximum, 1e-12)),
            np.maximum(
                [float(row["vertical_maximum_variance"]) for row in records], 1e-12
            ) / np.maximum(maximum, 1e-12) ** 2,
        )
        grid_t = np.linspace(*config.temperature_bounds_eV, 45)
        grid_log_n = np.linspace(
            math.log10(config.density_bounds_m3[0]),
            math.log10(config.density_bounds_m3[1]),
            45,
        )
        mesh_t, mesh_log_n = np.meshgrid(grid_t, grid_log_n)
        figure, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
        for column, slice_sticking in enumerate((0.85, 0.925, 1.0)):
            points = np.asarray([
                scale_parameters(
                    t,
                    10.0**log_n,
                    config.temperature_bounds_eV,
                    config.density_bounds_m3,
                    slice_sticking,
                    config.electron_sticking_bounds,
                )
                for t, log_n in zip(mesh_t.ravel(), mesh_log_n.ravel())
            ])
            mean, _ = horizontal_gp.predict(points)
            rms_mean, rms_variance = log_rms_gp.predict(points)
            max_mean, max_variance = log_max_gp.predict(points)
            from scipy.special import ndtr

            probability = ndtr(
                (math.log(config.vertical_rms_acceptance) - rms_mean)
                / np.sqrt(rms_variance)
            ) * ndtr(
                (math.log(config.vertical_max_acceptance) - max_mean)
                / np.sqrt(max_variance)
            )
            top = axes[0, column].contourf(mesh_t, mesh_log_n, mean.reshape(mesh_t.shape), levels=20)
            bottom = axes[1, column].contourf(mesh_t, mesh_log_n, probability.reshape(mesh_t.shape), levels=np.linspace(0, 1, 11), vmin=0, vmax=1)
            axes[0, column].set_title(rf"$s_e={slice_sticking:.3f}$")
            axes[1, column].set(xlabel=r"$T_e$ [eV]", ylabel=r"$\log_{{10}}n_0$")
            axes[0, column].set(ylabel=r"$\log_{{10}}n_0$")
        figure.colorbar(top, ax=axes[0, :], label=r"GP mean $J_{xy}$")
        figure.colorbar(bottom, ax=axes[1, :], label="P(vertical constraints)")
        save(figure, output, "gp_local_exponential_slices")

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    axes[0].scatter(100 * rms, horizontal, c=sticking, cmap="viridis")
    axes[0].axvline(100 * config.vertical_rms_acceptance, color="tab:red", ls=":")
    axes[0].set(xlabel="vertical RMS [% mg]", ylabel=r"$J_{xy}$", title="Horizontal/vertical trade-off")
    axes[1].plot(index, 100 * rms, "o-", label="RMS")
    axes[1].axhline(100 * config.vertical_rms_acceptance, color="tab:red", ls=":")
    axes[1].set(xlabel="evaluation", ylabel="[% mg]", title="RMS constraint")
    axes[2].plot(index, 100 * maximum, "o-", label="maximum")
    axes[2].axhline(100 * config.vertical_max_acceptance, color="tab:red", ls=":")
    axes[2].set(xlabel="evaluation", ylabel="[% mg]", title="Maximum constraint")
    save(figure, output, "constrained_optimization_diagnostics")

    rows = force_rows(config, best)
    particles = np.asarray([int(row["particle_id"]) for row in rows])
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.7), constrained_layout=True)
    for axis, experimental, experimental_error, simulated, simulated_error, title in (
        (axes[0], "experimental_tangential_N", "experimental_tangential_sigma_N", "simulated_tangential_N", "simulated_tangential_sem_N", "Tangential"),
        (axes[1], "experimental_normal_N", "experimental_normal_sigma_N", "corrected_normal_N", "corrected_normal_sem_N", "Radial"),
    ):
        axis.errorbar(particles - 0.06, [float(row[experimental]) * 1e12 for row in rows], yerr=[float(row[experimental_error]) * 1e12 for row in rows], fmt="o", label="experiment")
        axis.errorbar(particles + 0.06, [float(row[simulated]) * 1e12 for row in rows], yerr=[float(row[simulated_error]) * 1e12 for row in rows], fmt="s", label="simulation")
        axis.set(xlabel="particle", ylabel="force [pN]", title=title, xticks=particles)
        axis.legend()
    vertical = np.asarray([float(row["vertical_force_over_weight"]) for row in rows])
    metadata, arrays = final_artifacts(config, best)
    weight = abs(float(arrays["mean_gravity_force_N"][0, 2]))
    vertical_error = np.asarray([float(row["vertical_force_sem_N"]) / weight for row in rows])
    axes[2].errorbar(particles, 100 * vertical, yerr=100 * vertical_error, fmt="o")
    axes[2].axhline(0.0, color="0.4", ls=":")
    axes[2].axhspan(-5, 5, color="tab:green", alpha=0.08)
    axes[2].set(xlabel="particle", ylabel=r"$F_z/mg$ [%]", title="Vertical balance", xticks=particles)
    save(figure, output, "best_force_comparison")

    z = arrays["simulation_positions_m"][:, 2]
    required = arrays["required_field_sim_V_m"]
    field = metadata["field"]
    z_grid = np.linspace(metadata["quadratic_z_min_m"], metadata["quadratic_z_max_m"], 400)
    bounded = np.clip(z_grid, field["z_min_m"], field["z_max_m"])
    values = field["E_infinity_V_m"] - field["amplitude_V_m"] * np.exp(
        -(bounded - field["z_reference_m"]) / field["length_m"]
    )
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.7), constrained_layout=True)
    axes[0].plot(z_grid * 1e3, values / 1e3, label="exponential field")
    axes[0].plot(z * 1e3, required / 1e3, "o", label="required")
    axes[0].set(xlabel="z [mm]", ylabel="E [kV/m]", title="Final exponential field")
    axes[0].legend()
    directory = evaluation_directory(config, best)
    stage_rms = []
    stage_change = []
    for path in sorted(directory.glob("stage_*.json")):
        if path.stem.endswith(("_fields", "_presheath_background")):
            continue
        stage = json.loads(path.read_text())
        if stage.get("confirmation_stage"):
            continue
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as archive:
            force = np.asarray(archive["mean_total_force_N"][:, 2]) / abs(float(archive["mean_gravity_force_N"][0, 2]))
        stage_rms.append(100 * math.sqrt(float(np.mean(force**2))))
        stage_change.append(100 * float(stage["relative_field_change"]))
    axes[1].plot(range(1, len(stage_rms) + 1), stage_rms, "o-", label="RMS [% mg]")
    axes[1].plot(range(1, len(stage_change) + 1), stage_change, "s--", label="max dE/E [%]")
    axes[1].set(xlabel="inner stage", title="Inner convergence")
    axes[1].legend()
    save(figure, output, "best_exponential_field_and_convergence")

    anchor_rows = [row for row in records if int(row["evaluation_index"]) in (0, 1, 2)]
    comparison_rows = anchor_rows[:2] + (
        [] if int(best_source["evaluation_index"]) in (0, 1) else [best_source]
    )
    labels = [
        "anchor 42" if int(row["evaluation_index"]) == 0 else
        "anchor 52" if int(row["evaluation_index"]) == 1 else
        f"best {int(row['evaluation_index'])}"
        for row in comparison_rows
    ]
    figure, axes = plt.subplots(1, 3, figsize=(12, 4.2), constrained_layout=True)
    axes[0].bar(labels, [float(row["horizontal_component"]) for row in comparison_rows])
    axes[0].set(ylabel=r"$J_{xy}$", title="Horizontal objective")
    axes[1].bar(labels, [100 * float(row["vertical_rms_over_weight"]) for row in comparison_rows])
    axes[1].axhline(100 * config.vertical_rms_acceptance, color="tab:red", ls=":")
    axes[1].set(ylabel="[% mg]", title="Vertical RMS")
    axes[2].bar(labels, [100 * float(row["vertical_max_abs_over_weight"]) for row in comparison_rows])
    axes[2].axhline(100 * config.vertical_max_acceptance, color="tab:red", ls=":")
    axes[2].set(ylabel="[% mg]", title="Maximum vertical residual")
    for axis in axes:
        axis.tick_params(axis="x", rotation=20)
    save(figure, output, "anchors_42_52_vs_best")
    atomic = {
        "best_primary_evaluation": best_source,
        "selected_independent_validation": best,
        "initial_anchor_evaluations": anchor_rows,
        "field_parameters": {
            name: field[name]
            for name in ("E_infinity_V_m", "amplitude_V_m", "length_m", "z_reference_m")
        },
    }
    (output / "best_local_exponential.json").write_text(json.dumps(atomic, indent=2) + "\n")


if __name__ == "__main__":
    main()
