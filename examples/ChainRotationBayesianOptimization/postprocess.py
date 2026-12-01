#!/usr/bin/env python3
"""Create optimization, force, field, and diagnostic figures."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from bayesian_optimization import HeteroscedasticGP, scale_parameters
from simulation import (
    artifact_prefix,
    evaluation_case,
    final_stage_prefix,
    load_config,
    read_stage,
    smoke_config,
)


def save_figure(figure: plt.Figure, output: Path, stem: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    figure.savefig(output / f"{stem}.png", dpi=220, bbox_inches="tight")
    figure.savefig(output / f"{stem}.pdf", bbox_inches="tight")
    plt.close(figure)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def records_for(config):
    rows = read_csv(config.output_dir / "evaluations.csv")
    for row in rows:
        for name in row:
            if name in {
                "charge_sem_above_one_percent",
                "stationarity_warning",
                "vertical_ci_contains_zero",
                "field_converged",
                "physically_acceptable",
            }:
                row[name] = row[name].lower() == "true"
            elif name != "case_name":
                row[name] = float(row[name])
        row["evaluation_index"] = int(row["evaluation_index"])
    return rows


def case_for_record(config, row):
    return evaluation_case(
        config,
        int(row["evaluation_index"]),
        float(row["electron_temperature_eV"]),
        float(row["reference_density_m3"]),
        float(row.get("electron_sticking_probability", 1.0)),
    )


def plot_optimizer(config, records, output: Path) -> HeteroscedasticGP:
    indices = np.asarray([row["evaluation_index"] for row in records])
    objective = np.asarray([row["objective"] for row in records])
    uncertainty = np.sqrt([row["objective_variance"] for row in records])
    running_best = np.minimum.accumulate(objective)
    figure, axes = plt.subplots(1, 3, figsize=(17, 4.5), constrained_layout=True)
    axes[0].errorbar(
        indices, objective, yerr=uncertainty, fmt="o", capsize=3, label="evaluation"
    )
    axes[0].plot(indices, running_best, "k-", label="best so far")
    axes[0].set(xlabel="BO evaluation", ylabel="standardized objective J")
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    acquisition = np.asarray([row["noisy_expected_improvement"] for row in records])
    probability = np.asarray(
        [row["probability_of_one_percent_improvement"] for row in records]
    )
    axes[1].plot(indices, acquisition, "o-", color="tab:purple", label="noisy EI")
    probability_axis = axes[1].twinx()
    probability_axis.plot(
        indices,
        probability,
        "s--",
        color="tab:orange",
        label="P(>1% improvement)",
    )
    axes[1].axhline(0.0, color="black", lw=0.7)
    probability_axis.axhline(0.05, color="tab:red", ls=":", label="stop threshold")
    axes[1].set(xlabel="BO evaluation", ylabel="noisy expected improvement")
    probability_axis.set(ylabel="probability", ylim=(-0.02, 1.02))
    axes[1].grid(alpha=0.25)
    lines = axes[1].lines + probability_axis.lines
    axes[1].legend(lines, [line.get_label() for line in lines], fontsize=8)
    scatter = axes[2].scatter(
        [row["electron_temperature_eV"] for row in records],
        [row["reference_density_m3"] for row in records],
        c=objective,
        cmap="viridis_r",
        s=55,
    )
    for row in records:
        axes[2].annotate(
            str(row["evaluation_index"]),
            (row["electron_temperature_eV"], row["reference_density_m3"]),
            xytext=(4, 3),
            textcoords="offset points",
            fontsize=8,
        )
    axes[2].set(xlabel=r"$T_e$ [eV]", ylabel=r"$n_0$ [m$^{-3}$]", yscale="log")
    axes[2].grid(alpha=0.25)
    figure.colorbar(scatter, ax=axes[2], label="J")
    save_figure(figure, output, "optimization_history")

    points = np.asarray(
        [
            scale_parameters(
                row["electron_temperature_eV"],
                row["reference_density_m3"],
                config.temperature_bounds_eV,
                config.density_bounds_m3,
                (
                    row["electron_sticking_probability"]
                    if config.vertical_mode
                    else None
                ),
                config.electron_sticking_bounds,
            )
            for row in records
        ]
    )
    gp = HeteroscedasticGP().fit(points, objective, uncertainty**2)
    te = np.linspace(*config.temperature_bounds_eV, 101)
    density = np.geomspace(*config.density_bounds_m3, 111)
    TT, NN = np.meshgrid(te, density)
    best_row = min(records, key=lambda row: row["objective"])
    best_sticking = float(best_row.get("electron_sticking_probability", 1.0))
    grid = np.asarray(
        [
            scale_parameters(
                t,
                n,
                config.temperature_bounds_eV,
                config.density_bounds_m3,
                best_sticking if config.vertical_mode else None,
                config.electron_sticking_bounds,
            )
            for t, n in zip(TT.ravel(), NN.ravel())
        ]
    )
    mean, variance = gp.predict(grid)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for axis, values, title in (
        (axes[0], mean, "GP posterior mean"),
        (axes[1], np.sqrt(variance), "GP posterior standard deviation"),
    ):
        image = axis.pcolormesh(
            TT, NN, values.reshape(TT.shape), shading="auto", cmap="viridis"
        )
        axis.scatter(
            [row["electron_temperature_eV"] for row in records],
            [row["reference_density_m3"] for row in records],
            facecolors="none",
            edgecolors="white",
        )
        axis.set(
            xlabel=r"$T_e$ [eV]", ylabel=r"$n_0$ [m$^{-3}$]", yscale="log", title=title
        )
        figure.colorbar(image, ax=axis)
    save_figure(figure, output, "gp_posterior")
    return gp


def plot_best_forces(config, best, output: Path) -> None:
    case = case_for_record(config, best)
    path = config.output_dir / "evaluations" / case.name / "force_comparison.csv"
    rows = read_csv(path)
    particle = np.asarray([int(row["particle_id"]) for row in rows])
    value = lambda name: np.asarray([float(row[name]) for row in rows]) * 1.0e12
    columns = 3 if config.vertical_mode else 2
    figure, axes = plt.subplots(1, columns, figsize=(6 * columns, 4.7), constrained_layout=True)
    axes[0].errorbar(
        particle,
        value("experimental_tangential_N"),
        yerr=value("experimental_tangential_sigma_N"),
        fmt="o",
        capsize=3,
        label="experiment",
    )
    axes[0].errorbar(
        particle,
        value("simulated_tangential_N"),
        yerr=value("simulated_tangential_sem_N"),
        fmt="s",
        capsize=3,
        label="simulation",
    )
    axes[1].errorbar(
        particle,
        value("experimental_normal_N"),
        yerr=value("experimental_normal_sigma_N"),
        fmt="o",
        capsize=3,
        label="experiment",
    )
    axes[1].errorbar(
        particle,
        value("corrected_normal_N"),
        yerr=value("corrected_normal_sem_N"),
        fmt="s",
        capsize=3,
        label="simulation + radial field",
    )
    if config.vertical_mode:
        axes[2].errorbar(
            particle,
            value("mean_vertical_force_N"),
            yerr=1.96 * value("vertical_force_sem_N"),
            fmt="s",
            capsize=3,
            label="simulation, 95% CI",
        )
        axes[2].axhline(0.0, color="black", lw=0.8, label="equilibrium")
    titles = ["Tangential force", "Normal force"]
    if config.vertical_mode:
        titles.append("Vertical total force")
    for axis, title in zip(axes, titles):
        axis.axhline(0.0, color="black", lw=0.8)
        axis.set(xlabel="particle", ylabel="force [pN]", title=title, xticks=particle)
        axis.grid(alpha=0.25)
        axis.legend()
    save_figure(figure, output, "best_force_comparison")

    figure, axis = plt.subplots(figsize=(7.5, 4.8), constrained_layout=True)
    axis.plot(particle, value("simulated_normal_N"), "o-", label="OpenDust normal")
    axis.plot(particle, value("radial_field_force_N"), "s-", label=r"$Q_i G r_i$")
    axis.plot(particle, value("corrected_normal_N"), "^-", label="sum")
    axis.errorbar(
        particle,
        value("experimental_normal_N"),
        yerr=value("experimental_normal_sigma_N"),
        fmt="ko",
        capsize=3,
        label="experiment",
    )
    axis.axhline(0.0, color="black", lw=0.8)
    axis.set(xlabel="particle", ylabel="normal force [pN]", xticks=particle)
    axis.grid(alpha=0.25)
    axis.legend()
    save_figure(figure, output, "best_normal_force_decomposition")


def plot_inner_iterations(config, best, output: Path) -> None:
    case = case_for_record(config, best)
    final_prefix = final_stage_prefix(config, case)
    final_iteration = int(final_prefix.name.split("_")[1])
    stages = [
        read_stage(artifact_prefix(config, case, iteration))
        for iteration in range(1, final_iteration + 1)
    ]
    positions = stages[-1][1]["simulation_positions_m"]
    particle = stages[-1][1]["particle_ids"]
    z_grid = np.linspace(
        -0.5 * float(stages[-1][0]["height_m"]),
        0.5 * float(stages[-1][0]["height_m"]),
        500,
    )
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.7), constrained_layout=True)
    for iteration, (metadata, arrays) in enumerate(stages, 1):
        field = metadata["field"]
        clipped = np.clip(z_grid, field["z_min_m"], field["z_max_m"])
        values = (
            field["E0_V_m"]
            + field["alpha_V_m2"] * clipped
            + field["beta_V_m3"] * clipped**2
        )
        axes[0].plot(z_grid * 1e3, values / 1e3, label=str(iteration))
        axes[1].plot(
            particle,
            arrays["mean_charge_C"] / 1.602176634e-19,
            "o-",
            label=str(iteration),
        )
    axes[0].axvspan(
        float(stages[-1][0]["quadratic_z_min_m"]) * 1e3,
        float(stages[-1][0]["quadratic_z_max_m"]) * 1e3,
        alpha=0.12,
        color="tab:blue",
        label="quadratic interval",
    )
    axes[0].scatter(
        positions[:, 2] * 1e3, np.zeros(len(positions)), marker="|", color="black"
    )
    axes[0].set(xlabel="z [mm]", ylabel="E(z) [kV/m]", title="Field stages")
    axes[1].set(
        xlabel="particle",
        ylabel="mean charge [e]",
        title="Charge iteration",
        xticks=particle,
    )
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend(title="stage", ncol=2)
    save_figure(figure, output, "best_inner_iterations")


def plot_vertical_diagnostics(config, records, best, output: Path) -> None:
    if not config.vertical_mode:
        return
    case = case_for_record(config, best)
    final_prefix = final_stage_prefix(config, case)
    final_iteration = int(final_prefix.name.split("_")[1])
    stages = [
        read_stage(artifact_prefix(config, case, iteration))
        for iteration in range(1, final_iteration + 1)
    ]
    _, arrays = stages[-1]
    burn_in = int(stages[-1][0]["burn_in_step"])
    particle = arrays["particle_ids"]
    electron = np.mean(arrays["electron_charging_current_A"][burn_in:], axis=0) * 1e15
    ion = np.mean(arrays["ion_charging_current_A"][burn_in:], axis=0) * 1e15
    figure, axes = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    indices = [row["evaluation_index"] for row in records]
    for key, label in (
        ("tangential_component", r"$J_\varphi$"),
        ("normal_component", r"$J_r$"),
        ("vertical_component", r"$J_z$"),
    ):
        axes[0, 0].plot(indices, [row[key] for row in records], "o-", label=label)
    axes[0, 0].set(xlabel="BO evaluation", ylabel="component", yscale="log", title="Objective components")
    axes[0, 0].legend()
    scatter = axes[0, 1].scatter(
        [100 * row["vertical_rms_over_weight"] for row in records],
        [row["tangential_component"] + row["normal_component"] for row in records],
        c=[row["electron_sticking_probability"] for row in records],
        cmap="viridis",
    )
    axes[0, 1].axvline(100 * config.vertical_rms_acceptance, color="tab:red", ls=":")
    axes[0, 1].set(xlabel=r"vertical RMS [% of $m_dg$]", ylabel=r"$J_\varphi+J_r$", title="Horizontal/vertical trade-off")
    figure.colorbar(scatter, ax=axes[0, 1], label=r"$s_e$")
    axes[1, 0].plot(particle, electron, "o-", label="electron current")
    axes[1, 0].plot(particle, ion, "s-", label="reconstructed ion current")
    axes[1, 0].axhline(0.0, color="black", lw=0.8)
    axes[1, 0].set(xlabel="particle", ylabel="charging current [fA]", title="Final charging-current balance", xticks=particle)
    axes[1, 0].legend()
    stage_number = np.arange(1, final_iteration + 1)
    changes = [100 * meta["relative_field_change"] for meta, _ in stages]
    relaxation = [meta.get("next_field_relaxation", 1.0) for meta, _ in stages]
    axes[1, 1].plot(stage_number, changes, "o-", label="max field change [%]")
    second = axes[1, 1].twinx()
    second.plot(stage_number, relaxation, "s--", color="tab:orange", label=r"$\eta$")
    axes[1, 1].axhline(100 * config.field_convergence_tolerance, color="tab:red", ls=":")
    axes[1, 1].set(xlabel="inner stage", ylabel="field change [%]", title="Relaxed-field convergence")
    second.set_ylabel(r"relaxation $\eta$")
    lines = axes[1, 1].lines + second.lines
    axes[1, 1].legend(lines, [line.get_label() for line in lines], fontsize=8)
    for axis in axes.flat:
        axis.grid(alpha=0.25)
    save_figure(figure, output, "vertical_optimization_diagnostics")


def plot_validation_comparison(config, best, output: Path) -> None:
    path = config.output_dir / "validation_result.json"
    if not config.vertical_mode or not path.is_file():
        return
    validation = json.loads(path.read_text(encoding="utf-8"))
    labels = ["optimization", "independent seed"]
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
    axes[0].bar(labels, [best["objective"], validation["objective"]])
    axes[0].set(ylabel="J", title="Total objective")
    x = np.arange(3)
    width = 0.36
    axes[1].bar(
        x - width / 2,
        [best["tangential_component"], best["normal_component"], best["vertical_component"]],
        width,
        label="optimization",
    )
    axes[1].bar(
        x + width / 2,
        [validation["tangential_component"], validation["normal_component"], validation["vertical_component"]],
        width,
        label="independent seed",
    )
    axes[1].set(xticks=x, xticklabels=[r"$J_\varphi$", r"$J_r$", r"$J_z$"], ylabel="component", title="Objective components")
    axes[1].legend()
    axes[2].bar(
        labels,
        [100 * best["vertical_rms_over_weight"], 100 * validation["vertical_rms_over_weight"]],
    )
    axes[2].axhline(100 * config.vertical_rms_acceptance, color="tab:red", ls=":", label="acceptance")
    axes[2].set(ylabel=r"RMS [% of $m_dg$]", title="Vertical balance")
    axes[2].legend()
    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
    save_figure(figure, output, "validation_comparison")


def _diagnostic_fields(prefix: Path):
    with np.load(
        prefix.with_name(prefix.name + "_fields.npz"), allow_pickle=False
    ) as data:
        labels = tuple(
            str(value) if not isinstance(value, bytes) else value.decode("utf-8")
            for value in (
                data["plane_labels"] if "plane_labels" in data else np.asarray(["xz"])
            )
        )
        transverse = np.asarray(
            data["transverse_m"] if "transverse_m" in data else data["x_m"]
        )
        potential = np.asarray(data["potential_V"])
        density = np.asarray(data["ion_density_m3"])
        if potential.ndim == 2:
            potential = potential[None, ...]
            density = density[None, ...]
        return labels, transverse, np.asarray(data["z_m"]), potential, density


def plot_best_diagnostics(config, best, output: Path) -> None:
    case = case_for_record(config, best)
    prefix = final_stage_prefix(config, case)
    labels, transverse, z, potential, density = _diagnostic_fields(prefix)
    figure, axes = plt.subplots(
        2,
        len(labels),
        figsize=(6 * len(labels), 8),
        constrained_layout=True,
        squeeze=False,
    )
    for column, label in enumerate(labels):
        normalized = density[column] / float(best["reference_density_m3"])
        if normalized.shape == (len(z), len(transverse)):
            normalized = normalized.T
        plane_potential = potential[column]
        if plane_potential.shape == (len(z), len(transverse)):
            plane_potential = plane_potential.T
        image = axes[0, column].pcolormesh(
            z * 1e3, transverse * 1e3, normalized, shading="auto", cmap="viridis"
        )
        figure.colorbar(image, ax=axes[0, column], label=r"$n_i/n_0$")
        image = axes[1, column].pcolormesh(
            z * 1e3,
            transverse * 1e3,
            plane_potential,
            shading="auto",
            cmap="coolwarm",
        )
        figure.colorbar(image, ax=axes[1, column], label="potential [V]")
        axes[0, column].set_title(label.upper())
        for axis in axes[:, column]:
            axis.set(xlabel="z [mm]", ylabel=f"{label[0]} [mm]")
    save_figure(figure, output, "best_density_potential_maps")


def write_report(config, records, best, output: Path) -> None:
    state = json.loads(
        (config.output_dir / "optimizer_state.json").read_text(encoding="utf-8")
    )
    validation_path = config.output_dir / "validation_result.json"
    validation = (
        json.loads(validation_path.read_text(encoding="utf-8"))
        if validation_path.is_file()
        else None
    )
    report = f"""# Bayesian optimization report

- Completed evaluations: {len(records)}
- Stop reason: `{state.get("stop_reason", "not available")}`
- Best evaluation: {int(best["evaluation_index"])}
- Electron temperature: {float(best["electron_temperature_eV"]):.8g} eV
- Quasineutral density: {float(best["reference_density_m3"]):.8g} m^-3
- Electron sticking probability: {float(best.get("electron_sticking_probability", 1.0)):.8g}
- Objective: {float(best["objective"]):.8g} ± {float(best["objective_std"]):.3g}
- Tangential component: {float(best["tangential_component"]):.8g}
- Normal component: {float(best["normal_component"]):.8g}
- Vertical component: {float(best.get("vertical_component", 0.0)):.8g}
- Vertical RMS / weight: {100*float(best.get("vertical_rms_over_weight", 0.0)):.4g}%
- Vertical max / weight: {100*float(best.get("vertical_max_abs_over_weight", 0.0)):.4g}%
- Field converged: {bool(best.get("field_converged", True))}
- Physically acceptable: {bool(best.get("physically_acceptable", True))}
- Fitted radial gradient: {float(best["radial_gradient_V_m2"]):.8g} ± {float(best["radial_gradient_std_V_m2"]):.3g} V/m²
- Superions in every production evaluation: {int(best["particle_count"])}
- Independent validation: {"confirmed" if validation and validation.get("confirmed") else "not confirmed or unavailable"}
"""
    (output / "report.md").write_text(report, encoding="utf-8")
    (output / "best_evaluation.json").write_text(
        json.dumps(best, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=HERE / "optimization_config.json"
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.output_dir is not None:
        from dataclasses import replace

        config = replace(config, output_dir=args.output_dir.resolve())
    if args.smoke:
        config = smoke_config(config)
    records = records_for(config)
    if not records:
        raise RuntimeError(f"no completed evaluations in {config.output_dir}")
    output = config.output_dir / "figures"
    plot_optimizer(config, records, output)
    acceptable = [row for row in records if row.get("physically_acceptable", True)]
    best = min(acceptable or records, key=lambda row: row["objective"])
    plot_best_forces(config, best, output)
    plot_inner_iterations(config, best, output)
    plot_vertical_diagnostics(config, records, best, output)
    plot_validation_comparison(config, best, output)
    plot_best_diagnostics(config, best, output)
    write_report(config, records, best, output)
    print(f"wrote Bayesian-optimization report to {output}")


if __name__ == "__main__":
    main()
