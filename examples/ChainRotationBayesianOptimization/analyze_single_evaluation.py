#!/usr/bin/env python3
"""Create a detailed, self-contained analysis of one completed BO evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ELEMENTARY_CHARGE_C = 1.602176634e-19


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: np.asarray(archive[name]) for name in archive.files}


def read_csv(path: Path) -> list[dict[str, float]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return [
            {name: float(value) for name, value in row.items()}
            for row in csv.DictReader(stream)
        ]


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(figure: plt.Figure, output: Path, stem: str) -> None:
    figure.savefig(output / f"{stem}.png", dpi=220, bbox_inches="tight")
    figure.savefig(output / f"{stem}.pdf", bbox_inches="tight")
    plt.close(figure)


def field_values(field: dict, z_m: np.ndarray) -> np.ndarray:
    clipped = np.clip(z_m, float(field["z_min_m"]), float(field["z_max_m"]))
    return (
        float(field["E0_V_m"])
        + float(field["alpha_V_m2"]) * clipped
        + float(field["beta_V_m3"]) * clipped**2
    )


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "font.size": 10,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evaluation = args.evaluation.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    configure_style()

    objective = load_json(evaluation / "objective.json")
    stages = []
    for iteration in range(1, 7):
        kind = "constant" if iteration == 1 else "quadratic"
        prefix = evaluation / f"stage_{iteration:02d}_{kind}"
        stages.append((load_json(prefix.with_suffix(".json")), load_npz(prefix.with_suffix(".npz"))))
    final_meta, final = stages[-1]
    comparison = read_csv(evaluation / "force_comparison.csv")
    particle = final["particle_ids"].astype(int)
    pN = 1.0e12

    # 1. Geometry.
    lab = final["laboratory_positions_m"] * 1e3
    sim = final["simulation_positions_m"] * 1e3
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    for axis, a, b, xlab, ylab, title in (
        (axes[0], lab[:, 0], lab[:, 1], "x [mm]", "y [mm]", "Chain geometry: XY"),
        (axes[1], sim[:, 0], sim[:, 2], "x [mm]", "z [mm]", "Simulation geometry: XZ"),
        (axes[2], sim[:, 1], sim[:, 2], "y [mm]", "z [mm]", "Simulation geometry: YZ"),
    ):
        axis.plot(a, b, color="0.65", lw=1)
        axis.scatter(a, b, c=particle, cmap="viridis", s=55, zorder=3)
        for pid, xx, yy in zip(particle, a, b):
            axis.annotate(str(pid), (xx, yy), xytext=(5, 4), textcoords="offset points")
        axis.set(xlabel=xlab, ylabel=ylab, title=title)
        axis.set_aspect("equal", adjustable="datalim")
    axes[1].invert_yaxis()
    axes[2].invert_yaxis()
    save(figure, output, "01_geometry")

    # 2. Charges and charge convergence.
    charge_e = final["mean_charge_C"] / ELEMENTARY_CHARGE_C
    charge_sem_e = final["sem_charge_C"] / ELEMENTARY_CHARGE_C
    charge_ci_e = 1.96 * np.abs(charge_sem_e)
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    axes[0].errorbar(particle, charge_e, yerr=charge_ci_e, fmt="o-", capsize=4, label="mean ± 95% CI")
    axes[0].set(xlabel="particle", ylabel=r"charge $Q/e$", title="Final charge along the chain", xticks=particle)
    for pid, value, rel in zip(particle, charge_e, final["relative_charge_sem"] * 100):
        axes[0].annotate(f"{value:.0f}\nSEM {rel:.2f}%", (pid, value), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=8)
    for iteration, (_, arrays) in enumerate(stages, 1):
        axes[1].plot(particle, arrays["mean_charge_C"] / ELEMENTARY_CHARGE_C, "o-", label=f"stage {iteration}")
    axes[1].set(xlabel="particle", ylabel=r"mean charge $Q/e$", title="Charge convergence across field stages", xticks=particle)
    axes[1].legend(ncol=2, fontsize=8)
    save(figure, output, "02_charges")

    # 3. Experimental force comparison and standardized residuals.
    value = lambda name: np.asarray([row[name] for row in comparison])
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True, height_ratios=(2.2, 1))
    axes[0, 0].errorbar(particle - 0.05, value("experimental_tangential_N") * pN, yerr=value("experimental_tangential_sigma_N") * pN, fmt="o", capsize=3, label="experiment (1σ)")
    axes[0, 0].errorbar(particle + 0.05, value("simulated_tangential_N") * pN, yerr=value("simulated_tangential_sem_N") * pN, fmt="s", capsize=3, label="OpenDust (SEM)")
    axes[0, 1].errorbar(particle - 0.05, value("experimental_normal_N") * pN, yerr=value("experimental_normal_sigma_N") * pN, fmt="o", capsize=3, label="experiment (1σ)")
    axes[0, 1].errorbar(particle + 0.05, value("corrected_normal_N") * pN, yerr=value("corrected_normal_sem_N") * pN, fmt="s", capsize=3, label=r"OpenDust + $QGr$ (SEM)")
    tangential_sigma = np.sqrt(value("experimental_tangential_sigma_N")**2 + value("simulated_tangential_sem_N")**2)
    normal_sigma = np.sqrt(value("experimental_normal_sigma_N")**2 + value("corrected_normal_sem_N")**2)
    residual_t = (value("simulated_tangential_N") - value("experimental_tangential_N")) / tangential_sigma
    residual_r = (value("corrected_normal_N") - value("experimental_normal_N")) / normal_sigma
    axes[1, 0].bar(particle, residual_t)
    axes[1, 1].bar(particle, residual_r)
    for axis, title in zip(axes[0], ("Tangential force", "Normal force")):
        axis.axhline(0, color="black", lw=0.8)
        axis.set(xlabel="particle", ylabel="force [pN]", title=title, xticks=particle)
        axis.legend()
    for axis, title in zip(axes[1], ("Tangential standardized residual", "Normal standardized residual")):
        axis.axhline(0, color="black", lw=0.8)
        axis.axhspan(-1, 1, color="tab:green", alpha=0.12)
        axis.axhline(2, color="tab:red", ls=":", lw=1)
        axis.axhline(-2, color="tab:red", ls=":", lw=1)
        axis.set(xlabel="particle", ylabel=r"$(F_{sim}-F_{exp})/\sigma_{comb}$", title=title, xticks=particle)
    save(figure, output, "03_force_comparison")

    # 4. Normal force decomposition.
    figure, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
    axis.plot(particle, value("simulated_normal_N") * pN, "o-", label="OpenDust transverse force")
    axis.plot(particle, value("radial_field_force_N") * pN, "s-", label=r"radial-field correction $Q_i G r_i$")
    axis.errorbar(particle, value("corrected_normal_N") * pN, yerr=value("corrected_normal_sem_N") * pN, fmt="^-", capsize=3, label="corrected simulation")
    axis.errorbar(particle, value("experimental_normal_N") * pN, yerr=value("experimental_normal_sigma_N") * pN, fmt="ko", capsize=3, label="experiment")
    axis.axhline(0, color="black", lw=0.8)
    axis.set(xlabel="particle", ylabel="normal force [pN]", title=rf"Normal-force decomposition; $G={objective['radial_gradient_V_m2']:.3e}\ \mathrm{{V/m^2}}$", xticks=particle)
    axis.legend(ncol=2)
    save(figure, output, "04_normal_force_decomposition")

    # 5. Field profiles, required field, and axial force balance.
    z_grid = np.linspace(-0.5 * final_meta["height_m"], 0.5 * final_meta["height_m"], 1000)
    dust_z = final["simulation_positions_m"][:, 2]
    next_field = final_meta["next_simulation_field"]
    figure, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    for iteration, (meta, _) in enumerate(stages, 1):
        axes[0, 0].plot(z_grid * 1e3, field_values(meta["field"], z_grid) / 1e3, label=str(iteration), alpha=0.82)
    axes[0, 0].axvspan(final_meta["quadratic_z_min_m"] * 1e3, final_meta["quadratic_z_max_m"] * 1e3, color="tab:blue", alpha=0.08, label="quadratic interval")
    axes[0, 0].scatter(dust_z * 1e3, np.zeros_like(dust_z), marker="|", color="black", s=80)
    axes[0, 0].set(xlabel="z [mm]", ylabel="E [kV/m]", title="Field profile in six stages")
    axes[0, 0].legend(title="stage", ncol=2, fontsize=8)
    axes[0, 1].plot(z_grid * 1e3, field_values(final_meta["field"], z_grid) / 1e3, label="field used in stage 6")
    axes[0, 1].plot(z_grid * 1e3, field_values(next_field, z_grid) / 1e3, "--", label="fit required after stage 6")
    axes[0, 1].errorbar(dust_z * 1e3, final["required_field_sim_V_m"] / 1e3, fmt="o", label="required at particles")
    axes[0, 1].scatter(dust_z * 1e3, final["input_field_sim_V_m"] / 1e3, marker="x", label="applied at particles")
    axes[0, 1].axvline(final_meta["quadratic_z_min_m"] * 1e3, color="0.5", ls=":")
    axes[0, 1].axvline(final_meta["quadratic_z_max_m"] * 1e3, color="0.5", ls=":")
    axes[0, 1].set(xlabel="z [mm]", ylabel="E [kV/m]", title="Final field versus force-balance requirement")
    axes[0, 1].legend(fontsize=8)
    axes[1, 0].bar(particle, final["normalized_force_imbalance"] * 100)
    axes[1, 0].axhspan(-5, 5, color="tab:green", alpha=0.12)
    axes[1, 0].axhline(0, color="black", lw=0.8)
    axes[1, 0].set(xlabel="particle", ylabel="axial imbalance [% of mg]", title="Residual of the axial force balance", xticks=particle)
    axes[1, 1].errorbar(particle, final["mean_total_force_N"][:, 2] * pN, yerr=1.96 * final["sem_total_force_N"][:, 2] * pN, fmt="o-", capsize=3, label="mean ± 95% CI")
    axes[1, 1].axhline(0, color="black", lw=0.8)
    axes[1, 1].set(xlabel="particle", ylabel=r"total $F_z$ [pN]", title="Total axial force using the applied stage-6 field", xticks=particle)
    axes[1, 1].legend()
    save(figure, output, "05_axial_field_and_balance")

    # 6. Force mechanisms in all Cartesian components.
    mechanisms = (
        ("orbit", final["mean_orbit_force_N"]),
        ("collection", final["mean_collection_force_N"]),
        ("dust-dust", final["mean_dust_dust_force_N"]),
        ("external", final["mean_external_force_N"]),
        ("gravity", final["mean_gravity_force_N"]),
        ("total", final["mean_total_force_N"]),
    )
    figure, axes = plt.subplots(1, 3, figsize=(17, 4.8), constrained_layout=True)
    for component, axis in enumerate(axes):
        for name, values_ in mechanisms:
            axis.plot(particle, values_[:, component] * pN, "o-", ms=3, label=name)
        axis.axhline(0, color="black", lw=0.8)
        axis.set(xlabel="particle", ylabel=f"F{'xyz'[component]} [pN]", title=f"Force mechanisms: {'xyz'[component].upper()}", xticks=particle)
    axes[-1].legend(fontsize=8, ncol=2)
    save(figure, output, "06_force_mechanisms_xyz")

    # 7. Convergence metrics across inner stages.
    change = np.asarray([meta["relative_field_change"] * 100 for meta, _ in stages])
    imbalance = np.asarray([100 * np.sqrt(np.mean(arrays["normalized_force_imbalance"]**2)) for _, arrays in stages])
    max_charge_sem = np.asarray([100 * np.max(arrays["relative_charge_sem"]) for _, arrays in stages])
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
    axes[0].plot(range(1, 7), change, "o-")
    axes[0].axhline(1, color="black", ls="--", lw=0.8)
    axes[0].set(xlabel="stage", ylabel="max field change [%]", title="Field iteration")
    axes[1].plot(range(1, 7), imbalance, "o-")
    axes[1].axhline(5, color="black", ls="--", lw=0.8)
    axes[1].set(xlabel="stage", ylabel="RMS imbalance [% of mg]", title="Axial force balance")
    axes[2].plot(range(1, 7), max_charge_sem, "o-")
    axes[2].axhline(1, color="black", ls="--", lw=0.8)
    axes[2].set(xlabel="stage", ylabel="maximum relative SEM [%]", title="Charge precision")
    for axis in axes:
        axis.set_yscale("log")
        axis.set_xticks(range(1, 7))
    save(figure, output, "07_inner_convergence")

    # 8. Density and potential maps. Stored arrays are (z, transverse), so transpose for pcolormesh.
    fields = load_npz(evaluation / "stage_06_quadratic_fields.npz")
    labels = [str(value) for value in fields["plane_labels"]]
    z = fields["z_m"] * 1e3
    transverse = fields["transverse_m"] * 1e3
    density = fields["ion_density_m3"] / objective["reference_density_m3"]
    potential = fields["potential_V"]
    figure, axes = plt.subplots(2, len(labels), figsize=(6 * len(labels), 8), constrained_layout=True, squeeze=False)
    vmax_density = np.nanpercentile(density, 99.5)
    vmax_potential = np.nanpercentile(np.abs(potential), 99.5)
    for column, label in enumerate(labels):
        im = axes[0, column].pcolormesh(z, transverse, density[column].T, shading="auto", cmap="viridis", vmin=0, vmax=vmax_density)
        figure.colorbar(im, ax=axes[0, column], label=r"$n_i/n_0$")
        im = axes[1, column].pcolormesh(z, transverse, potential[column].T, shading="auto", cmap="coolwarm", vmin=-vmax_potential, vmax=vmax_potential)
        figure.colorbar(im, ax=axes[1, column], label="potential [V]")
        transverse_particles = sim[:, 0] if label == "xz" else sim[:, 1]
        for axis in axes[:, column]:
            axis.scatter(sim[:, 2], transverse_particles, s=18, facecolors="none", edgecolors="white", linewidths=0.8)
            axis.set(xlabel="z [mm]", ylabel=f"{label[0]} [mm]")
        axes[0, column].set_title(label.upper() + " ion density")
        axes[1, column].set_title(label.upper() + " potential")
    save(figure, output, "08_density_potential_maps")

    # 9. Background axial profiles.
    background = load_npz(evaluation / "stage_06_quadratic_presheath_background.npz")
    sound_speed = math.sqrt(ELEMENTARY_CHARGE_C * objective["electron_temperature_eV"] / float(final_meta["config"]["ion_mass_kg"]))
    center = 0
    bg_z = background["z_m"] * 1e3
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
    axes[0].plot(bg_z, background["density_m3"][:, center] / objective["reference_density_m3"], label="axis")
    axes[0].plot(bg_z, np.mean(background["density_m3"], axis=1) / objective["reference_density_m3"], "--", label="radial mean")
    axes[1].plot(bg_z, background["axial_velocity_m_s"][:, center] / sound_speed if "axial_velocity_m_s" in background else final["background_axial_velocity_m_s"][:, center] / sound_speed)
    axes[2].plot(bg_z, background["potential_V"][:, center])
    axes[0].set(xlabel="z [mm]", ylabel=r"$n_i/n_0$", title="Background ion density")
    axes[1].set(xlabel="z [mm]", ylabel="Mach", title="Background axial Mach")
    axes[2].set(xlabel="z [mm]", ylabel="potential [V]", title="Background potential")
    axes[0].legend()
    save(figure, output, "09_background_profiles")

    # 10. Final-stage axial ion-density profile. Show both the exact central
    # diagnostic cell (wake peaks) and a narrow three-cell transverse average.
    center_index = int(np.argmin(np.abs(transverse)))
    band_indices = np.flatnonzero(np.abs(transverse) <= 0.06)
    center_profiles = density[:, :, center_index]
    band_profiles = np.mean(density[:, :, band_indices], axis=2)
    center_mean = np.mean(center_profiles, axis=0)
    band_mean = np.mean(band_profiles, axis=0)
    figure, axes = plt.subplots(2, 1, figsize=(11, 8), constrained_layout=True, sharex=True)
    for axis in axes:
        axis.axhline(1.0, color="0.35", ls=":", lw=1, label=r"$n_0$")
        axis.axvspan(
            final_meta["quadratic_z_min_m"] * 1e3,
            final_meta["quadratic_z_max_m"] * 1e3,
            color="tab:blue",
            alpha=0.06,
            label="quadratic-field interval",
        )
        for pid, position in zip(particle, dust_z * 1e3):
            axis.axvline(position, color="0.7", lw=0.7, alpha=0.65)
            axis.annotate(str(pid), (position, 0.985), xycoords=("data", "axes fraction"), ha="center", va="top", fontsize=8)
        axis.set(ylabel=r"ion density $n_i/n_0$")
    axes[0].plot(z, center_profiles[0], lw=1.1, alpha=0.65, label="XZ central cell")
    axes[0].plot(z, center_profiles[1], lw=1.1, alpha=0.65, label="YZ central cell")
    axes[0].plot(z, center_mean, color="black", lw=2.2, label="XZ/YZ mean")
    axes[0].set_title("Final stage: ion density on the exact chain axis")
    axes[0].legend(ncol=3, fontsize=8)
    axes[1].plot(z, band_profiles[0], lw=1.2, label="XZ, ±0.053 mm average")
    axes[1].plot(z, band_profiles[1], lw=1.2, label="YZ, ±0.053 mm average")
    axes[1].plot(z, band_mean, color="black", lw=2.2, label="XZ/YZ band mean")
    axes[1].plot(
        bg_z,
        background["density_m3"][:, 0] / objective["reference_density_m3"],
        "--",
        color="tab:red",
        lw=1.5,
        label="dust-free background on axis",
    )
    axes[1].set(
        xlabel="z [mm]",
        title="Narrow transverse average and dust-free presheath background",
    )
    axes[1].legend(ncol=2, fontsize=8)
    save(figure, output, "10_axial_ion_density_profile")

    # 13. Hypothetical Boltzmann-electron profile implied by the prescribed
    # axial field. The reference quasineutral density is placed at the upstream
    # domain boundary. With Te in eV, ne/n0 = exp((phi-phi_ref)/Te).
    field = final_meta["field"]
    domain_min = -0.5 * float(final_meta["height_m"])
    domain_max = 0.5 * float(final_meta["height_m"])
    q_min = float(field["z_min_m"])
    q_max = float(field["z_max_m"])
    e0 = float(field["E0_V_m"])
    alpha = float(field["alpha_V_m2"])
    beta = float(field["beta_V_m3"])
    antiderivative = lambda zz: e0 * zz + 0.5 * alpha * zz**2 + beta * zz**3 / 3.0
    e_left = e0 + alpha * q_min + beta * q_min**2
    e_right = e0 + alpha * q_max + beta * q_max**2
    z_boltzmann = np.linspace(domain_min, domain_max, 1201)
    integral_e_dz = np.empty_like(z_boltzmann)
    left = z_boltzmann <= q_min
    active = (z_boltzmann > q_min) & (z_boltzmann <= q_max)
    right = z_boltzmann > q_max
    integral_e_dz[left] = e_left * (z_boltzmann[left] - domain_min)
    upstream_drop = e_left * (q_min - domain_min)
    integral_e_dz[active] = upstream_drop + antiderivative(z_boltzmann[active]) - antiderivative(q_min)
    active_drop = antiderivative(q_max) - antiderivative(q_min)
    integral_e_dz[right] = upstream_drop + active_drop + e_right * (z_boltzmann[right] - q_max)
    potential_relative_V = -integral_e_dz
    boltzmann_ratio = np.exp(potential_relative_V / float(objective["electron_temperature_eV"]))
    boltzmann_density = float(objective["reference_density_m3"]) * boltzmann_ratio
    imposed_field = np.where(left, e_left, np.where(right, e_right, e0 + alpha * z_boltzmann + beta * z_boltzmann**2))

    figure, axes = plt.subplots(3, 1, figsize=(11, 10), constrained_layout=True, sharex=True)
    for axis in axes:
        axis.axvspan(q_min * 1e3, q_max * 1e3, color="tab:blue", alpha=0.07, label="quadratic-field interval")
        for pid, position in zip(particle, dust_z * 1e3):
            axis.axvline(position, color="0.75", lw=0.7, alpha=0.7)
            axis.annotate(str(pid), (position, 0.985), xycoords=("data", "axes fraction"), ha="center", va="top", fontsize=8)
    axes[0].plot(z_boltzmann * 1e3, imposed_field / 1e3, lw=2)
    axes[0].set(ylabel=r"$E_z$ [kV/m]", title="Prescribed final axial field")
    axes[1].plot(z_boltzmann * 1e3, potential_relative_V, lw=2, color="tab:orange")
    axes[1].set(ylabel=r"$\varphi(z)-\varphi_{inlet}$ [V]", title=r"Potential obtained from $E_z=-d\varphi/dz$")
    axes[2].plot(z_boltzmann * 1e3, boltzmann_ratio, lw=2.4, color="tab:green", label="Boltzmann electrons")
    axes[2].plot(bg_z, np.mean(background["density_m3"], axis=1) / float(objective["reference_density_m3"]), "--", color="tab:red", lw=1.4, label="dust-free ion density, radial mean")
    axes[2].axhline(1.0, color="0.35", ls=":", lw=1, label=r"reference $n_0$")
    axes[2].set(xlabel="z [mm]", ylabel=r"density / $n_0$", yscale="log", title=r"Hypothetical $n_e=n_0\exp[(\varphi-\varphi_{inlet})/T_e]$")
    axes[2].legend(ncol=2, fontsize=8)
    save(figure, output, "13_boltzmann_electron_density")

    boltzmann_rows = [
        {"z_m": zz, "electric_field_V_m": ee, "potential_relative_to_inlet_V": pp, "electron_density_m3": nn, "electron_density_over_n0": rr, "inside_quadratic_interval": q_min <= zz <= q_max}
        for zz, ee, pp, nn, rr in zip(z_boltzmann, imposed_field, potential_relative_V, boltzmann_density, boltzmann_ratio)
    ]
    write_csv(output / "boltzmann_electron_density.csv", boltzmann_rows)
    particle_boltzmann_rows = []
    for pid, zz in zip(particle, dust_z):
        pp = float(np.interp(zz, z_boltzmann, potential_relative_V))
        rr = math.exp(pp / float(objective["electron_temperature_eV"]))
        particle_boltzmann_rows.append({"particle_id": int(pid), "z_m": zz, "potential_relative_to_inlet_V": pp, "electron_density_m3": float(objective["reference_density_m3"]) * rr, "electron_density_over_n0": rr})
    write_csv(output / "boltzmann_electron_density_at_particles.csv", particle_boltzmann_rows)

    # Tables.
    particle_rows = []
    for index, pid in enumerate(particle):
        row = {"particle_id": int(pid), "x_lab_m": final["laboratory_positions_m"][index, 0], "y_lab_m": final["laboratory_positions_m"][index, 1], "z_lab_m": final["laboratory_positions_m"][index, 2], "z_sim_m": dust_z[index]}
        row.update(comparison[index])
        row.update({"charge_mean_C": final["mean_charge_C"][index], "charge_sem_C": final["sem_charge_C"][index], "charge_ci95_low_C": final["confidence_low_charge_C"][index], "charge_ci95_high_C": final["confidence_high_charge_C"][index], "charge_tau_int_s": final["tau_int_s_charge_C"][index], "charge_effective_sample_size": final["effective_sample_size_charge_C"][index], "charge_relative_sem": final["relative_charge_sem"][index], "required_field_V_m": final["required_field_sim_V_m"][index], "applied_field_V_m": final["input_field_sim_V_m"][index], "axial_force_imbalance_over_mg": final["normalized_force_imbalance"][index], "total_Fx_N": final["mean_total_force_N"][index, 0], "total_Fy_N": final["mean_total_force_N"][index, 1], "total_Fz_N": final["mean_total_force_N"][index, 2]})
        particle_rows.append(row)
    write_csv(output / "particle_analysis.csv", particle_rows)
    stage_rows = []
    for iteration, (meta, arrays) in enumerate(stages, 1):
        stage_rows.append({"stage": iteration, "kind": "constant" if iteration == 1 else "quadratic", "mach": meta["mach"], "E0_V_m": meta["field"]["E0_V_m"], "alpha_V_m2": meta["field"]["alpha_V_m2"], "beta_V_m3": meta["field"]["beta_V_m3"], "relative_field_change": meta["relative_field_change"], "axial_imbalance_rms_over_mg": np.sqrt(np.mean(arrays["normalized_force_imbalance"]**2)), "maximum_relative_charge_sem": np.max(arrays["relative_charge_sem"]), "stationarity_warning": meta["stationarity_warning"], "duration_s": meta["stage_duration_s"]})
    write_csv(output / "stage_convergence.csv", stage_rows)

    rms_imbalance = float(np.sqrt(np.mean(final["normalized_force_imbalance"]**2)))
    max_imbalance = float(np.max(np.abs(final["normalized_force_imbalance"])))
    warning_particles = particle[final["stationarity_warning_charge_C"]].tolist()
    report = f"""# Detailed analysis: evaluation 025

## Plasma and numerical parameters

- Electron temperature: **{objective['electron_temperature_eV']:.6g} eV**
- Quasineutral density: **{objective['reference_density_m3']:.6e} m^-3**
- Electron Debye length: **{objective['screening_length_m']*1e3:.4f} mm**
- Cylinder radius / height: **{objective['domain_radius_m']*1e3:.4f} / {objective['domain_height_m']*1e3:.4f} mm**
- Superions: **{objective['particle_count']}**, weight **{objective['superion_weight']:.3f} real ions/superion**
- Final inlet Mach: **{final_meta['mach']:.5f}**
- Production duration: **{final_meta['steps']*final_meta['dt_s']/final_meta['ion_plasma_period_s']:.1f} ion plasma periods**; burn-in **{final_meta['burn_in_step']*final_meta['dt_s']/final_meta['ion_plasma_period_s']:.1f}**

## Force objective

- Total objective: **J = {objective['objective']:.4f} ± {objective['objective_std']:.4f}**
- Tangential component: **{objective['tangential_component']:.4f}**, corresponding combined-residual RMS **{math.sqrt(2*objective['tangential_component']):.3f} σ**
- Normal component: **{objective['normal_component']:.4f}**, corresponding combined-residual RMS **{math.sqrt(2*objective['normal_component']):.3f} σ**
- Fitted radial-field gradient: **G = ({objective['radial_gradient_V_m2']:.4e} ± {objective['radial_gradient_std_V_m2']:.2e}) V/m²**
- Moving-block bootstrap: **{objective['bootstrap_replicates']} replicates**, block length **{objective['block_length']} samples**

## Charge statistics

- Charge range: **{charge_e.min():.0f} to {charge_e.max():.0f} e**
- Relative charge SEM range: **{100*final['relative_charge_sem'].min():.3f}% to {100*final['relative_charge_sem'].max():.3f}%**
- Charge effective sample size: **{final['effective_sample_size_charge_C'].min():.1f} to {final['effective_sample_size_charge_C'].max():.1f}**
- Charge stationarity warning particles: **{warning_particles if warning_particles else 'none'}**

## Axial field and force balance

- Stage-6 field: E0 = **{final_meta['field']['E0_V_m']:.4g} V/m**, α = **{final_meta['field']['alpha_V_m2']:.4g} V/m²**, β = **{final_meta['field']['beta_V_m3']:.4g} V/m³**
- Active quadratic interval: **[{final_meta['quadratic_z_min_m']*1e3:.4f}, {final_meta['quadratic_z_max_m']*1e3:.4f}] mm**; constant endpoint values outside
- Max proposed field change after stage 6: **{100*objective['final_relative_field_change']:.2f}%**
- Axial force-balance RMS residual: **{100*rms_imbalance:.2f}% of mg**
- Maximum particle axial residual: **{100*max_imbalance:.2f}% of mg**

The transverse-force optimum is statistically good, especially after fitting the radial field. The charge means are precise (<1% SEM), but the run carries a stationarity warning and the axial-field iteration has not reached a strict 1% fixed-point criterion: the next fitted field differs by 4.60% at the worst particle. Use this evaluation as the BO optimum, while treating the final axial field as converged to several-percent rather than sub-percent accuracy.

## Files

- `particle_analysis.csv`: per-particle geometry, charges, experimental/simulated forces, uncertainties, fields, and force balance.
- `stage_convergence.csv`: all six inner stages and convergence metrics.
- Figures `01`–`10` and `13`: geometry, charge, force comparison, radial correction, axial balance, force mechanisms, convergence, plasma maps, background profiles, final axial ion-density profile, and the hypothetical Boltzmann-electron profile.
"""
    (output / "REPORT.md").write_text(report, encoding="utf-8")
    (output / "objective.json").write_text(json.dumps(objective, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote detailed analysis to {output}")


if __name__ == "__main__":
    main()
