"""Four plasma updates, one reference, and sixteen independent displacements."""
import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

HERE = Path(__file__).resolve().parent
BO = HERE.parent / "ChainRotationBayesianOptimization"
sys.path.insert(0, str(BO))
import simulation as sim  # noqa: E402

CSV = HERE / "particle_configurations_xyz_m.csv"
BASE = BO / "async_constant_optimization_config.json"


def configurations():
    header = ",".join(f"{a}{i}" for i in range(1, 9) for a in "xyz")
    if CSV.read_text().splitlines()[0] != header:
        raise ValueError("Expected x1,y1,z1,...,x8,y8,z8 in metres")
    r = np.loadtxt(CSV, delimiter=",", skiprows=1).reshape(17, 8, 3)
    h = np.ptp(r[0, :, 2]) / 21
    expected = np.zeros_like(r)
    expected[1:9, :, 0] = expected[9:, :, 2] = h * np.eye(8)
    if (np.any(r[0, :, :2]) or not np.all(np.diff(r[0, :, 2]) > h)
            or not np.allclose(r - r[0], expected, rtol=0, atol=1e-14)):
        raise ValueError("Expected vertical chain, +x runs 1..8, +z runs 9..16")
    return r


def settings(out):
    params = json.loads((HERE / "config.json").read_text())
    keys = ("neutral_temperature_K", "pressure_Pa", "dust_diameter_m",
            "dust_density_kg_m3", "gravity_m_s2")
    cfg = replace(sim.load_config(BASE), output_dir=out, experimental_force_csv=CSV,
                  particle_count=params["production_ions"],
                  **{k: params[k] for k in keys})
    case = sim.evaluation_case(cfg, 0, params["electron_temperature_eV"],
                               params["reference_density_m3"])
    return params, cfg, case


def geometry(cfg, case, r, index):
    # Translate z once using the reference. Keep the cylinder fixed for all runs.
    length = math.sqrt(sim.EPSILON_0_F_M * case.electron_temperature_eV /
                       (sim.ELEMENTARY_CHARGE_C * case.reference_density_m3))
    span = float(np.ptp(r[0, :, 2]))
    radius = float(np.linalg.norm(r[:, :, :2], axis=-1).max())
    height = (span + cfg.quadratic_upstream_extension_m + cfg.quadratic_downstream_extension_m
              + (cfg.upstream_constant_screening_lengths
                 + cfg.downstream_constant_screening_lengths) * length)
    lo = -height / 2 + cfg.upstream_constant_screening_lengths * length
    hi = height / 2 - cfg.downstream_constant_screening_lengths * length
    top = lo + cfg.quadratic_upstream_extension_m
    pos = r[index].copy()
    pos[:, 2] += top - r[0, 0, 2]
    return sim.OptimizationGeometry(
        np.arange(1, 9), r[index], pos, length,
        radius + cfg.radial_buffer_screening_lengths * length, height, span,
        radius, lo, hi, top + span / 2)


def fit_trap(z, q, force_z, cfg, frequency, *, z_bounds):
    if not np.all(q < 0):
        raise ValueError("Radial confinement requires negative mean charges")
    weight = cfg.dust_mass_kg * cfg.gravity_m_s2
    # Parameterize by E(lo) and the two endpoint slopes times the span.
    # E' is linear, so bounding both endpoints also bounds the whole interval.
    lo, hi = z_bounds
    span = hi - lo
    if not (lo <= z.min() < z.max() <= hi):
        raise ValueError("Field bounds must cover the reference chain")
    t = (z - lo) / span
    design = np.column_stack((np.ones_like(t), t - t**2/2, t**2/2))
    min_gradient = 1.0  # V/m², small positive margin against a zero slope
    lower = [-np.inf, min_gradient * span, min_gradient * span]
    fit = lsq_linear((q / weight)[:, None] * design, -(force_z + weight) / weight,
                     bounds=(lower, np.inf), method="bvls")
    if not fit.success:
        raise RuntimeError(f"Monotone field fit failed: {fit.message}")
    value, left, right = fit.x
    e2 = (right - left) / (2 * span**2)
    e1 = left / span - 2 * e2 * lo
    e0 = value - lo * (e1 + lo * e2)
    slopes = e1 + 2 * e2 * np.asarray(z_bounds)
    if not np.all(slopes > 0):
        raise ValueError("Non-increasing dust field")
    kappa = -cfg.dust_mass_kg * (2 * np.pi * frequency / np.sqrt(-q).mean())**2
    return dict(E0_V_m=e0, E1_V_m2=e1, E2_V_m3=e2,
                z_bounds_m=list(z_bounds), endpoint_gradients_V_m2=slopes.tolist(),
                kappa_V_m2=kappa, z_star_m=0.0)


def prefix(cfg, index):
    return cfg.output_dir / f"run_{index:02d}"


def prepare(params, cfg, case, r):
    geo = geometry(cfg, case, r, 0)
    history = []
    for stage in range(1, 5):
        n = params["preliminary_ions"] if stage < 4 else cfg.particle_count
        path = sim.run_stage(replace(cfg, particle_count=n), case, geo, stage)
        meta, _ = sim.read_stage(path)
        history.append(dict(stage=stage, ions=n, mach=meta["mach"],
                            input_V_m=meta["field"]["E0_V_m"], **meta["next_field_update"]))
        sim.atomic_write_json(cfg.output_dir / "iterations.json", {"iterations": history})
    print("Reference run at the fourth updated field", flush=True)
    sim.run_stage(cfg, case, geo, 5, prefix_override=prefix(cfg, 0), skip_field_update=True)
    meta, data = sim.read_stage(prefix(cfg, 0))
    p = data["nonexternal_force_history_N"][meta["burn_in_step"]:]
    trap = fit_trap(r[0, :, 2], data["mean_charge_C"], p.mean(0)[:, 2],
                    cfg, params["radial_frequency_Hz"],
                    z_bounds=(r[:, :, 2].min(), r[:, :, 2].max()))
    sim.atomic_write_json(cfg.output_dir / "fields.json", dict(
        parameters=params, reference=meta["fingerprint"], plasma_V_m=meta["field"]["E0_V_m"],
        mach=meta["mach"], trap=trap, dust_mass_kg=cfg.dust_mass_kg,
        radial_frequencies_Hz=(np.sqrt(data["mean_charge_C"] * trap["kappa_V_m2"]
                                       / cfg.dust_mass_kg) / (2*np.pi)).tolist()))


def reference(params, cfg):
    fields = json.loads((cfg.output_dir / "fields.json").read_text())
    meta, data = sim.read_stage(prefix(cfg, 0))
    if (fields["reference"] != meta["fingerprint"] or fields["parameters"] != params
            or meta["experimental_sha256"] != sim._sha256(CSV)
            or meta["config"] != json.loads(json.dumps(sim.config_payload(cfg), default=str))):
        raise ValueError("Reference mismatch, rerun prepare")
    return fields, meta, data


def displace(params, cfg, case, r, index):
    _, meta, data = reference(params, cfg)
    sim.run_stage(cfg, replace(case, seed=case.seed + index, name=f"shift_{index:02d}"),
                  geometry(cfg, case, r, index), 5,
                  field_override=sim._field_from_dict(meta["field"]),
                  initial_charges_override=data["mean_charge_C"],
                  parent_override=meta["fingerprint"], prefix_override=prefix(cfg, index),
                  skip_field_update=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["prepare", "shift", "analyze"])
    parser.add_argument("--index", type=int, choices=range(1, 17))
    parser.add_argument("--output", type=Path, default=HERE / "results_2p19")
    args = parser.parse_args()
    params, cfg, case = settings(args.output.resolve())
    r = configurations()
    if args.step == "prepare":
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        prepare(params, cfg, case, r)
    elif args.step == "shift":
        if args.index is None:
            parser.error("shift requires --index 1..16")
        displace(params, cfg, case, r, args.index)
    else:
        from reconstruction import analyze
        fields, meta, _ = reference(params, cfg)
        analyze(cfg, r, fields, meta, [prefix(cfg, i) for i in range(17)])


if __name__ == "__main__":
    main()
