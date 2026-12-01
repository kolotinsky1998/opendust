#!/usr/bin/env python3
"""Frozen-ion feasibility test for quadratic charge and axial-field profiles.

The ion orbit and collection forces are kept at their final simulated means.
For every trial charge profile the dust--dust Coulomb force is recomputed.
This is deliberately a post-processing sensitivity test, not a self-consistent
replacement for a PIC iteration.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import elementary_charge, epsilon_0
from scipy.optimize import minimize


K_COULOMB = 1.0 / (4.0 * np.pi * epsilon_0)


def read_force_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {key: np.asarray([float(row[key]) for row in rows]) for key in rows[0]}


def dust_force(positions: np.ndarray, charges: np.ndarray) -> np.ndarray:
    out = np.zeros_like(positions)
    for i in range(len(charges)):
        delta = positions[i] - positions
        distance = np.linalg.norm(delta, axis=1)
        mask = np.arange(len(charges)) != i
        out[i] = np.sum(
            K_COULOMB * charges[i] * charges[mask, None]
            * delta[mask] / distance[mask, None] ** 3,
            axis=0,
        )
    return out


def profiles(theta: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c0, c1, c2, f0, f1, f2 = theta
    charge = -elementary_charge * 1.0e4 * (c0 + c1 * x + c2 * x * x)
    field = 1.0e3 * (f0 + f1 * x + f2 * x * x)
    return charge, field


def constraints(x_grid: np.ndarray):
    def values(theta: np.ndarray) -> np.ndarray:
        c0, c1, c2, f0, f1, f2 = theta
        c = c0 + c1 * x_grid + c2 * x_grid**2
        f = f0 + f1 * x_grid + f2 * x_grid**2
        dc = c1 + 2 * c2 * x_grid
        df = f1 + 2 * f2 * x_grid
        return np.r_[c - 1.0, 3.5 - c, -dc, f - 1.0, 5.0 - f, df, -f2]
    return {"type": "ineq", "fun": values}


def weighted_radial_fit(
    force_xy: np.ndarray,
    charges: np.ndarray,
    positions_lab: np.ndarray,
    table: dict[str, np.ndarray],
) -> tuple[float, np.ndarray, np.ndarray, float, float, float]:
    xy = positions_lab[:, :2]
    radius = np.linalg.norm(xy, axis=1)
    er = xy / radius[:, None]
    et = np.column_stack((-er[:, 1], er[:, 0]))
    radial = np.sum(force_xy * er, axis=1)
    tangential = np.sum(force_xy * et, axis=1)
    a = charges * radius
    variance_r = table["experimental_normal_sigma_N"] ** 2 + table["simulated_normal_sem_N"] ** 2
    variance_t = table["experimental_tangential_sigma_N"] ** 2 + table["simulated_tangential_sem_N"] ** 2
    weight = 1.0 / variance_r
    gradient = np.sum(weight * a * (table["experimental_normal_N"] - radial)) / np.sum(weight * a * a)
    corrected = radial + a * gradient
    jr = 0.5 * np.mean((corrected - table["experimental_normal_N"]) ** 2 / variance_r)
    jt = 0.5 * np.mean((tangential - table["experimental_tangential_N"]) ** 2 / variance_t)
    return gradient, radial, corrected, tangential, jt, jr


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    data = np.load(args.evaluation / "stage_06_quadratic.npz")
    table = read_force_csv(args.evaluation / "force_comparison.csv")
    positions = data["simulation_positions_m"]
    positions_lab = data["laboratory_positions_m"]
    z = positions[:, 2]
    x = (z - z.min()) / (z.max() - z.min())
    fixed = data["mean_orbit_force_N"] + data["mean_collection_force_N"]
    gravity = data["mean_gravity_force_N"][:, 2]
    mg = float(np.mean(gravity))
    original_q = data["mean_charge_C"]
    original_e = data["input_field_sim_V_m"]

    def metrics(theta: np.ndarray):
        q, field = profiles(theta, x)
        dd = dust_force(positions, q)
        nonexternal = fixed + dd
        residual = nonexternal[:, 2] + gravity + q * field
        gradient, radial, corrected, tangential, jt, jr = weighted_radial_fit(
            nonexternal[:, :2], q, positions_lab, table
        )
        return q, field, dd, residual, gradient, radial, corrected, tangential, jt, jr

    # Baseline uses the actual, non-quadratic charge and field arrays.
    base_dd = dust_force(positions, original_q)
    base_nonexternal = fixed + base_dd
    base_residual = base_nonexternal[:, 2] + gravity + original_q * original_e
    base_g, base_r, base_rc, base_t, base_jt, base_jr = weighted_radial_fit(
        base_nonexternal[:, :2], original_q, positions_lab, table
    )

    qmag_fit = np.polyfit(x, -original_q / elementary_charge / 1e4, 2)[::-1]
    field_fit = np.polyfit(x, original_e / 1e3, 2)[::-1]
    theta0 = np.r_[qmag_fit, field_fit]
    con = constraints(np.linspace(0.0, 1.0, 41))

    def vertical_objective(theta: np.ndarray) -> float:
        return float(np.mean((metrics(theta)[3] / mg) ** 2))

    # Sweep regularization strengths. Scaling makes lambda dimensionless.
    qscale = 0.25
    escale = 0.25
    solutions = []
    starts = [theta0, np.array([2.5, -0.2, -0.05, 2.3, 0.8, -0.15])]
    for lam in [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]:
        def objective(theta: np.ndarray) -> float:
            q, field, *_ = metrics(theta)
            regularization = np.mean(((-q / elementary_charge / 1e4 + original_q / elementary_charge / 1e4) / qscale) ** 2)
            regularization += np.mean(((field / 1e3 - original_e / 1e3) / escale) ** 2)
            return vertical_objective(theta) + lam * regularization
        best = None
        for start in starts:
            trial = minimize(objective, start, method="SLSQP", constraints=con,
                             options={"maxiter": 2500, "ftol": 1e-14})
            if best is None or trial.fun < best.fun:
                best = trial
        starts = [best.x, theta0]
        values = metrics(best.x)
        rms = float(np.sqrt(np.mean((values[3] / mg) ** 2)))
        solutions.append((lam, best.x, values, rms, float(np.max(np.abs(values[3] / mg)))))

    # Recommended compromise: smallest regularization avoiding the degenerate tail-charge solution.
    chosen = next(item for item in solutions if item[0] == 1e-4)
    lam, theta, values, rms, max_abs = chosen
    q, field, dd, residual, gradient, radial, corrected, tangential, jt, jr = values

    headers = [
        "particle_id", "x_chain", "z_mm", "original_charge_e", "fitted_charge_e",
        "original_field_V_m", "fitted_field_V_m", "original_vertical_residual_over_mg",
        "fitted_vertical_residual_over_mg", "experimental_tangential_N",
        "original_tangential_N", "fitted_tangential_N", "experimental_normal_N",
        "original_corrected_normal_N", "fitted_corrected_normal_N",
    ]
    with (args.output / "quadratic_charge_field_rebalance.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        for i in range(len(q)):
            writer.writerow([
                i + 1, x[i], z[i] * 1e3, original_q[i] / elementary_charge, q[i] / elementary_charge,
                original_e[i], field[i], base_residual[i] / mg, residual[i] / mg,
                table["experimental_tangential_N"][i], base_t[i], tangential[i],
                table["experimental_normal_N"][i], base_rc[i], corrected[i],
            ])

    with (args.output / "quadratic_charge_field_pareto.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["regularization", "vertical_rms_over_mg", "vertical_max_abs_over_mg", "approx_J_t", "approx_J_r", "approx_J"])
        for reg, _, vals, rr, mm in solutions:
            writer.writerow([reg, rr, mm, vals[8], vals[9], vals[8] + vals[9]])

    summary = {
        "method": "frozen ion orbit/collection; Coulomb dust-dust recomputed",
        "recommended_regularization": lam,
        "charge_coefficients_1e4e_in_normalized_x": theta[:3].tolist(),
        "field_coefficients_kV_m_in_normalized_x": theta[3:].tolist(),
        "original_vertical_rms_over_mg": float(np.sqrt(np.mean((base_residual / mg) ** 2))),
        "fitted_vertical_rms_over_mg": rms,
        "original_vertical_max_abs_over_mg": float(np.max(np.abs(base_residual / mg))),
        "fitted_vertical_max_abs_over_mg": max_abs,
        "original_approx_J": float(base_jt + base_jr),
        "fitted_approx_J": float(jt + jr),
        "original_approx_J_t": float(base_jt), "original_approx_J_r": float(base_jr),
        "fitted_approx_J_t": float(jt), "fitted_approx_J_r": float(jr),
        "original_radial_gradient_V_m2": float(base_g),
        "fitted_radial_gradient_V_m2": float(gradient),
    }
    (args.output / "quadratic_charge_field_rebalance.json").write_text(json.dumps(summary, indent=2) + "\n")

    particle = np.arange(1, len(q) + 1)
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.4), constrained_layout=True)
    ax = axes[0, 0]
    ax.plot(particle, -original_q / elementary_charge / 1e3, "o--", label="original PIC mean")
    ax.plot(particle, -q / elementary_charge / 1e3, "s-", label="quadratic compromise")
    ax.set(xlabel="Particle number", ylabel=r"$|Q|$ ($10^3 e$)", title="Charge magnitude")
    ax.grid(alpha=.25); ax.legend()
    ax = axes[0, 1]
    ax.plot(particle, original_e / 1e3, "o--", label="original applied field")
    ax.plot(particle, field / 1e3, "s-", label="refitted quadratic field")
    ax.set(xlabel="Particle number", ylabel=r"$E_z$ (kV/m)", title="Axial field at particles")
    ax.grid(alpha=.25); ax.legend()
    ax = axes[1, 0]
    ax.axhline(0, color="0.25", lw=1)
    ax.plot(particle, 100 * base_residual / mg, "o--", label="original")
    ax.plot(particle, 100 * residual / mg, "s-", label="quadratic charge + field")
    ax.set(xlabel="Particle number", ylabel=r"Vertical residual (% of $m_dg$)", title="Vertical force balance")
    ax.grid(alpha=.25); ax.legend()
    ax = axes[1, 1]
    for reg, _, vals, rr, _ in solutions:
        label = "unregularized" if reg == 0 else f"lambda={reg:g}"
        ax.scatter(vals[8] + vals[9], 100 * rr, s=45, label=label)
    ax.scatter(base_jt + base_jr, 100 * np.sqrt(np.mean((base_residual / mg) ** 2)), marker="*", s=140, label="original")
    ax.set(xlabel="Approx. transverse objective J (frozen-ion)", ylabel=r"Vertical RMS (% of $m_dg$)", title="Trade-off")
    ax.grid(alpha=.25); ax.legend(fontsize=8, ncol=2)
    fig.suptitle("Evaluation 025: post-hoc quadratic charge and field test")
    for ext in ("png", "pdf"):
        fig.savefig(args.output / f"14_quadratic_charge_field_rebalance.{ext}", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5), constrained_layout=True)
    exp_t, sig_t = table["experimental_tangential_N"], table["experimental_tangential_sigma_N"]
    exp_r, sig_r = table["experimental_normal_N"], table["experimental_normal_sigma_N"]
    axes[0].errorbar(particle, exp_t * 1e12, yerr=sig_t * 1e12, fmt="ko", capsize=3, label="experiment")
    axes[0].plot(particle, base_t * 1e12, "o--", label="original simulation")
    axes[0].plot(particle, tangential * 1e12, "s-", label="quadratic compromise")
    axes[0].set(xlabel="Particle number", ylabel="Tangential force (pN)", title="Tangential component")
    axes[1].errorbar(particle, exp_r * 1e12, yerr=sig_r * 1e12, fmt="ko", capsize=3, label="experiment")
    axes[1].plot(particle, base_rc * 1e12, "o--", label="original + optimal radial field")
    axes[1].plot(particle, corrected * 1e12, "s-", label="quadratic compromise + refitted radial field")
    axes[1].set(xlabel="Particle number", ylabel="Normal force (pN)", title="Normal component")
    for ax in axes:
        ax.grid(alpha=.25); ax.legend(fontsize=8)
    fig.suptitle("Cost of rebalancing in the transverse-force comparison")
    for ext in ("png", "pdf"):
        fig.savefig(args.output / f"15_rebalanced_transverse_forces.{ext}", dpi=220)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
