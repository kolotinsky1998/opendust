#!/usr/bin/env python3
"""Test Q_new = Q_PIC + a1*x + a2*x^2 with a monotone positive correction."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import elementary_charge
from scipy.optimize import minimize

from test_quadratic_charge_field_fit import dust_force, read_force_csv, weighted_radial_fit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    d = np.load(args.evaluation / "stage_06_quadratic.npz")
    table = read_force_csv(args.evaluation / "force_comparison.csv")
    pos = d["simulation_positions_m"]
    lab = d["laboratory_positions_m"]
    z = pos[:, 2]
    x = (z - z.min()) / (z.max() - z.min())
    q0 = d["mean_charge_C"]
    e0 = d["input_field_sim_V_m"]
    fixed = d["mean_orbit_force_N"] + d["mean_collection_force_N"]
    gravity = d["mean_gravity_force_N"][:, 2]
    mg = float(np.mean(gravity))

    def values(theta):
        a1, a2, f0, f1, f2 = theta
        correction = elementary_charge * 1e4 * (a1 * x + a2 * x*x)
        q = q0 + correction
        field = 1e3 * (f0 + f1*x + f2*x*x)
        nonexternal = fixed + dust_force(pos, q)
        residual = nonexternal[:, 2] + gravity + q*field
        radial = weighted_radial_fit(nonexternal[:, :2], q, lab, table)
        return correction, q, field, residual, radial

    grid = np.linspace(0, 1, 51)
    def constraints(theta):
        a1, a2, f0, f1, f2 = theta
        dq = a1*grid + a2*grid**2
        ddq = a1 + 2*a2*grid
        field = f0 + f1*grid + f2*grid**2
        dfield = f1 + 2*f2*grid
        q = q0/elementary_charge/1e4 + a1*x + a2*x*x
        return np.r_[dq, 1.5-dq, ddq, -q-1.0, field-1.0, 5.0-field, dfield, -f2]

    def objective(theta):
        return float(np.mean((values(theta)[3]/mg)**2))

    starts = [
        np.array([0.0, 0.1, 2.3, 1.0, -0.3]),
        np.array([0.1, 0.1, 2.2, 1.2, -0.4]),
        np.array([0.0, 0.0, 2.2, 0.8, -0.1]),
    ]
    best = None
    for start in starts:
        trial = minimize(objective, start, method="SLSQP",
                         constraints={"type": "ineq", "fun": constraints},
                         options={"maxiter": 3000, "ftol": 1e-14})
        if best is None or trial.fun < best.fun:
            best = trial

    correction, q, field, residual, radial_fit = values(best.x)
    base_nonexternal = fixed + dust_force(pos, q0)
    base_residual = base_nonexternal[:, 2] + gravity + q0*e0
    base_radial = weighted_radial_fit(base_nonexternal[:, :2], q0, lab, table)
    g, _, corrected, tangential, jt, jr = radial_fit
    bg, _, base_corrected, base_tangential, bjt, bjr = base_radial

    result = {
        "correction_coefficients_1e4e": best.x[:2].tolist(),
        "field_coefficients_kV_m": best.x[2:].tolist(),
        "original_vertical_rms_over_mg": float(np.sqrt(np.mean((base_residual/mg)**2))),
        "additive_vertical_rms_over_mg": float(np.sqrt(np.mean((residual/mg)**2))),
        "original_vertical_max_abs_over_mg": float(np.max(np.abs(base_residual/mg))),
        "additive_vertical_max_abs_over_mg": float(np.max(np.abs(residual/mg))),
        "original_approx_J": float(bjt+bjr),
        "additive_approx_J": float(jt+jr),
        "radial_gradient_V_m2": float(g),
        "interpretation": "Q_new = Q_PIC + e*1e4*(a1*x+a2*x^2); correction is nonnegative and monotone",
    }
    (args.output / "additive_electron_flux_correction.json").write_text(json.dumps(result, indent=2)+"\n")

    with (args.output / "additive_electron_flux_correction.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["particle_id", "x_chain", "original_charge_e", "charge_correction_e", "new_charge_e", "original_field_V_m", "new_field_V_m", "original_residual_over_mg", "new_residual_over_mg"])
        for i in range(len(x)):
            writer.writerow([i+1, x[i], q0[i]/elementary_charge, correction[i]/elementary_charge,
                             q[i]/elementary_charge, e0[i], field[i], base_residual[i]/mg, residual[i]/mg])

    p = np.arange(1, len(x)+1)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2), constrained_layout=True)
    axes[0,0].plot(p, -q0/elementary_charge/1e3, "o--", label="PIC charge")
    axes[0,0].plot(p, -q/elementary_charge/1e3, "s-", label="PIC + electron correction")
    axes[0,0].set(xlabel="Particle number", ylabel=r"$|Q|$ ($10^3e$)", title="Local PIC structure is retained")
    axes[0,1].plot(p, correction/elementary_charge/1e3, "s-")
    axes[0,1].set(xlabel="Particle number", ylabel=r"Positive correction ($10^3e$)", title="Monotone additive correction")
    axes[1,0].plot(p, e0/1e3, "o--", label="original field")
    axes[1,0].plot(p, field/1e3, "s-", label="refitted quadratic field")
    axes[1,0].set(xlabel="Particle number", ylabel=r"$E_z$ (kV/m)", title="Axial field")
    axes[1,1].axhline(0, color="0.25", lw=1)
    axes[1,1].plot(p, 100*base_residual/mg, "o--", label="original")
    axes[1,1].plot(p, 100*residual/mg, "s-", label="additive model")
    axes[1,1].set(xlabel="Particle number", ylabel=r"Residual (% of $m_dg$)", title="Vertical balance")
    for ax in axes.flat:
        ax.grid(alpha=.25); ax.legend(fontsize=8) if ax.lines else None
    fig.suptitle("Evaluation 025: additive correction from a decreasing electron flux")
    for ext in ("png", "pdf"):
        fig.savefig(args.output / f"16_additive_electron_flux_correction.{ext}", dpi=220)
    plt.close(fig)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
