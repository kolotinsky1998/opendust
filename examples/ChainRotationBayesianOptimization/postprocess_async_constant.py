#!/usr/bin/env python3
"""Postprocess asynchronous constant-field horizontal-force optimization."""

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


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def number(row: dict[str, str], key: str, default: float = np.nan) -> float:
    value = row.get(key, "")
    return default if value == "" else float(value)


def save(figure: plt.Figure, directory: Path, stem: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(directory / f"{stem}.png", dpi=220, bbox_inches="tight")
    figure.savefig(directory / f"{stem}.pdf", bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=HERE / "async_constant_optimization_config.json"
    )
    args = parser.parse_args()
    raw = json.loads(args.config.read_text(encoding="utf-8"))
    output = Path(raw["output_dir"])
    if not output.is_absolute():
        output = (args.config.resolve().parent / output).resolve()
    values = rows(output / "evaluations.csv")
    if not values:
        raise RuntimeError("evaluations.csv contains no completed evaluations")
    values.sort(key=lambda item: int(item["evaluation_index"]))
    figures = output / "figures"
    index = np.asarray([int(item["evaluation_index"]) for item in values])
    objective = np.asarray([number(item, "objective") for item in values])

    figure, axes = plt.subplots(1, 3, figsize=(16, 4.7), constrained_layout=True)
    axes[0].errorbar(
        index,
        objective,
        yerr=[number(item, "objective_std") for item in values],
        fmt="o",
        ms=4,
        capsize=2,
        alpha=0.8,
    )
    axes[0].plot(index, np.minimum.accumulate(objective), "k-", label="best horizontal J")
    score_scale = "linear" if raw.get("normalized_profile_objective") else "log"
    axes[0].set(xlabel="evaluation index", ylabel=r"$J_{xy}$", yscale=score_scale)
    axes[0].legend()
    axes[1].plot(index, [number(item, "tangential_component") for item in values], "o-", ms=3, label=r"$J_\varphi$")
    axes[1].plot(index, [number(item, "normal_component") for item in values], "o-", ms=3, label=r"$J_r$")
    axes[1].set(xlabel="evaluation index", ylabel="horizontal component", yscale=score_scale)
    axes[1].legend()
    scatter = axes[2].scatter(
        [number(item, "electron_temperature_eV") for item in values],
        [number(item, "reference_density_m3") for item in values],
        c=objective,
        cmap="viridis_r",
        s=50,
    )
    axes[2].set(xlabel=r"$T_e$ [eV]", ylabel=r"$n_0$ [m$^{-3}$]", yscale="log")
    figure.colorbar(scatter, ax=axes[2], label=r"$J_{xy}$")
    for axis in axes:
        axis.grid(alpha=0.25)
    save(figure, figures, "01_horizontal_optimization")

    best = min(values, key=lambda item: number(item, "objective"))
    evaluation = output / "evaluations" / best["case_name"]
    force = rows(evaluation / "force_comparison.csv")
    particle = np.asarray([int(item["particle_id"]) for item in force])
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    axes[0].errorbar(particle, [number(item, "experimental_tangential_N") * 1e12 for item in force], yerr=[number(item, "experimental_tangential_sigma_N") * 1e12 for item in force], fmt="o", capsize=3, label="experiment")
    axes[0].errorbar(particle, [number(item, "simulated_tangential_N") * 1e12 for item in force], yerr=[number(item, "simulated_tangential_sem_N") * 1e12 for item in force], fmt="s", capsize=3, label="simulation")
    axes[0].set(title="Tangential force", xlabel="particle", ylabel="force [pN]")
    axes[1].errorbar(particle, [number(item, "experimental_normal_N") * 1e12 for item in force], yerr=[number(item, "experimental_normal_sigma_N") * 1e12 for item in force], fmt="o", capsize=3, label="experiment")
    axes[1].errorbar(particle, [number(item, "corrected_normal_N") * 1e12 for item in force], yerr=[number(item, "corrected_normal_sem_N") * 1e12 for item in force], fmt="s", capsize=3, label="simulation + fitted radial field")
    axes[1].set(title="Normal force", xlabel="particle", ylabel="force [pN]")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    save(figure, figures, "02_best_horizontal_forces")

    manifest = json.loads((evaluation / "evaluation_manifest.json").read_text(encoding="utf-8"))
    stages = []
    for iteration in range(1, int(manifest["final_iteration"]) + 1):
        prefix = evaluation / f"stage_{iteration:02d}_constant"
        metadata = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
        with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as data:
            stages.append(
                (
                    iteration,
                    float(metadata["field"]["E0_V_m"]),
                    float(metadata["mach"]),
                    np.asarray(data["mean_total_force_N"])[:, 2],
                    np.asarray(data["sem_total_force_N"])[:, 2],
                )
            )
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    axes[0].plot([item[0] for item in stages], [item[1] for item in stages], "o-", label=r"constant $E_z$")
    second = axes[0].twinx()
    second.plot([item[0] for item in stages], [item[2] for item in stages], "s--", color="tab:orange", label="Mach")
    axes[0].set(xlabel="self-consistency stage", ylabel=r"$E_z$ [V/m]", xticks=range(1, 5))
    second.set_ylabel("inlet Mach")
    final = stages[-1]
    axes[1].errorbar(particle, final[3] * 1e12, yerr=final[4] * 1e12, fmt="o", capsize=3)
    axes[1].axhline(0.0, color="black", lw=0.8)
    axes[1].axhline(np.mean(final[3]) * 1e12, color="tab:red", ls="--", label="chain mean")
    axes[1].set(title="Final vertical forces (diagnostic only)", xlabel="particle", ylabel="force [pN]")
    axes[1].legend()
    for axis in axes:
        axis.grid(alpha=0.25)
    save(figure, figures, "03_constant_field_self_consistency")


if __name__ == "__main__":
    main()
