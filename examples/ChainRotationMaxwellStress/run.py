"""Run one fixed eight-grain structure, optionally with Maxwell stress."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import jax
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO)]

from examples.ChainRotationBayesianOptimization.simulation import (
    _safe_collision_configuration,
    grid_workflow,
)
from opendust_jax import (
    ArgonNullCollisionModel,
    ArgonPresheathPlasmaSI,
    ChargingSubcyclingConfig,
    DustParticleSI,
    MaxwellStressConfig,
    OpenDustJAX,
    OutputConfig,
    PresheathEquilibrationConfig,
    QuadraticElectricFieldSI,
    SimulationConfigSI,
    load_presheath_background,
    prepare_presheath_background,
    presheath_preparation_speed_limit_m_s,
)
from opendust_jax.article_reproduction import save_iteration_artifact
from opendust_jax.correlation_analysis import normalized_autocorrelation


@dataclass(frozen=True)
class DustMaterial:
    dust_diameter_m: float
    dust_density_kg_m3: float
    gravity_m_s2: float

    @property
    def dust_mass_kg(self) -> float:
        return math.pi / 6 * self.dust_diameter_m**3 * self.dust_density_kg_m3


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "evaluation_027.json")
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    parser.add_argument("--seed", type=int, help="Production RNG seed (default: preset seed)")
    parser.add_argument("--background", type=Path, help="Reuse a compatible presheath NPZ")
    parser.add_argument("--maxwell", action="store_true", help="Enable 3-D potential sampling")
    parser.add_argument("--sphere-radii-um", type=float, nargs="+", default=(100, 150, 250))
    parser.add_argument("--sample-interval", type=int, help="Main ion steps between samples")
    parser.add_argument("--grid-points", type=int, help="Number of nodes per local cube axis")
    parser.add_argument("--quadrature-order", type=int, default=20)
    parser.add_argument("--samples-per-block", type=int)
    parser.add_argument("--potential-softening-um", type=float, default=0.0)
    parser.add_argument("--smoke", action="store_true", help="Small CPU exercise, not a physics run")
    observers = parser.add_mutually_exclusive_group()
    observers.add_argument("--chain-substeps", action="store_true",
                           help="Integrate all three ion-force components for every grain")
    observers.add_argument("--momentum-balance", action="store_true",
                        help="Compare direct, control-volume and conditional ion forces")
    parser.add_argument("--particle-id", type=int, default=1)
    parser.add_argument("--block-steps", type=int, nargs="+")
    return parser.parse_args()


def run(args: argparse.Namespace) -> tuple[Path, Path]:
    case = json.loads(args.config.read_text(encoding="utf-8"))
    plasma_params = case["plasma"].copy()
    plasma_params["electric_field"] = QuadraticElectricFieldSI(**plasma_params["electric_field"])
    plasma = ArgonPresheathPlasmaSI(**plasma_params)
    material = DustMaterial(**case["dust"])
    ids = np.asarray(case["particle_ids"])
    positions = np.asarray(case["simulation_positions_m"])
    xyz_lab = np.asarray(case["laboratory_positions_m"])
    dust = [
        DustParticleSI(
            position_m=tuple(position),
            radius_m=material.dust_diameter_m / 2,
            initial_charge_C=charge,
            charge_mode="self_consistent",
            electron_sticking_probability=case["electron_sticking_probability"],
        )
        for position, charge in zip(positions, case["initial_charges_C"], strict=True)
    ]
    common = case["simulation"].copy()
    dt, steps = common.pop("dt_s"), common.pop("steps")
    burn_in = case["burn_in_step"]
    background_options = case["presheath"].copy()
    common["force_backend"] = "cuda"
    if args.smoke:
        common.update(force_backend="jax", particle_count=64, step_chunk_size=5)
        steps, burn_in = 25, 7
        background_options.update(
            grid_spacing_screening_lengths=0.5, density_tolerance=1.0,
            flux_tolerance=1.0, consecutive_blocks=1, minimum_transit_times=0.5,
            block_transit_times=0.05, maximum_transit_times=5.0, averaging_blocks=1,
            minimum_samples_per_convergence_window=1,
        )
    if not 1 <= burn_in <= steps:
        raise ValueError("burn-in must be a main step in the production trajectory")

    maxwell = None
    if args.maxwell:
        maxwell = MaxwellStressConfig(
            radii_m=tuple(value * 1e-6 for value in args.sphere_radii_um),
            start_step=burn_in,
            interval=args.sample_interval if args.sample_interval is not None else (3 if args.smoke else 10),
            grid_points=args.grid_points if args.grid_points is not None else (7 if args.smoke else 13),
            quadrature_order=args.quadrature_order,
            samples_per_block=(args.samples_per_block if args.samples_per_block is not None
                               else (3 if args.smoke else 32)),
            softening_m=args.potential_softening_um * 1e-6,
        )

    collision_model = ArgonNullCollisionModel(
        plasma, maximum_relative_speed_m_s=presheath_preparation_speed_limit_m_s(plasma),
    )
    collision_subcycling, recommendation, _ = _safe_collision_configuration(plasma, collision_model)
    production = SimulationConfigSI(
        steps=steps, dt_s=dt, collision_subcycling=collision_subcycling,
        charging_subcycling=ChargingSubcyclingConfig(),
        **{**common, "seed": common["seed"] if getattr(args, "seed", None) is None else args.seed},
    )
    args.output.mkdir(parents=True, exist_ok=True)
    if args.background is None:
        print("Preparing presheath background", flush=True)
        background = prepare_presheath_background(
            plasma,
            SimulationConfigSI(
                steps=0, dt_s=recommendation.recommended_dt_s,
                collision_subcycling=collision_subcycling, **common,
            ),
            PresheathEquilibrationConfig(
                output_prefix=args.output / "presheath",
                source_block_size=min(4096, production.particle_count),
                **background_options,
            ),
            collision_model=collision_model,
        )
    else:
        background = load_presheath_background(args.background)
    engine = OpenDustJAX(
        plasma, production, dust, background=background, collision_model=collision_model,
        maxwell_stress=maxwell,
        output=OutputConfig(checkpoint_path=args.output / "structure_restart.npz"),
    )
    print(f"Running {steps} main steps, burn-in {burn_in}", flush=True)
    observer = None
    if getattr(args, "momentum_balance", False):
        from examples.ChainRotationMaxwellStress.momentum_balance import MomentumBalance
        observer = MomentumBalance(case, args.particle_id, args.sphere_radii_um)
    elif getattr(args, "chain_substeps", False):
        from examples.ChainRotationMaxwellStress.chain_substeps import ChainSubsteps
        observer = ChainSubsteps()
    if observer is not None:
        block_sizes = args.block_steps or ((2, 4) if args.smoke else (32, 64, 128))
        if min(block_sizes) < 1 or (steps - burn_in + 1) // max(block_sizes) < 4:
            raise ValueError("each block size must allow at least four full post-burn-in blocks")
    start = perf_counter()
    result = engine.run(multirate_observer=observer)
    production_wall_s = perf_counter() - start
    if getattr(args, "chain_substeps", False):
        observer.save(args.output, burn_in, block_sizes, result, ids, xyz_lab,
                      material.dust_mass_kg * material.gravity_m_s2)
    elif observer is not None:
        observer.save(args.output, burn_in, block_sizes)

    field = np.asarray([plasma.electric_field.value_V_m(z) for z in positions[:, 2]])
    inputs = dict(
        times_s=result.times_s,
        particle_ids=ids,
        laboratory_positions_m=xyz_lab,
        simulation_positions_m=positions,
        charge_history_C=result.dust_charges_C,
        orbit_force_history_N=result.dust_orbit_forces_N,
        collection_force_history_N=result.dust_collection_forces_N,
        dust_dust_force_history_N=result.dust_dust_forces_N,
        external_force_history_N=result.dust_external_forces_N,
    )
    summary = grid_workflow.summarize_result(result, burn_in, dt, field, material)
    arrays = {**inputs, **summary}
    metadata = {
        "status": "complete",
        "reference": case["reference"],
        "smoke": bool(args.smoke),
        "plasma": asdict(plasma),
        "simulation": asdict(production),
        "dust_particles": [asdict(grain) for grain in dust],
        "dust_material": asdict(material),
        "burn_in_step": burn_in,
        "production_wall_s": production_wall_s,
        "ion_plasma_period_s": 2 * np.pi / recommendation.ion_plasma_frequency_s,
        "background_fingerprint": background.fingerprint,
        "orbit_stationarity_warning": bool(np.any(summary["stationarity_warning_orbit_force_N"])),
    }
    if getattr(args, "chain_substeps", False):
        metadata["chain_substeps"] = dict(block_steps=block_sizes, particle_ids=ids.tolist())
    elif observer is not None:
        metadata["momentum_balance"] = dict(particle_id=args.particle_id, block_steps=block_sizes,
                                            radii_m=observer.radii.tolist())
    if maxwell is not None:
        stress = result.maxwell_stress
        assert stress is not None
        arrays.update({f"maxwell_{entry.name}": getattr(stress, entry.name) for entry in fields(stress)})
        sampled_orbit = result.dust_orbit_forces_N[stress.sample_steps]
        arrays["maxwell_matched_mean_direct_force_N"] = np.mean(sampled_orbit, axis=0, dtype=float)
        arrays["maxwell_delta_force_N"] = (
            stress.mean_maxwell_force_N - arrays["maxwell_matched_mean_direct_force_N"][:, None]
        )
        arrays["screened_stress_delta_force_N"] = (
            stress.mean_screened_force_N - arrays["maxwell_matched_mean_direct_force_N"][:, None]
        )
        orbit = result.dust_orbit_forces_N[burn_in:].astype(float)
        acf = np.full(orbit.shape[1:], np.nan)
        lag = maxwell.interval
        if lag < len(orbit):
            for index in np.ndindex(acf.shape):
                series = orbit[(slice(None), *index)]
                if np.ptp(series) > 0:
                    acf[index] = normalized_autocorrelation(series)[lag]
        arrays["maxwell_direct_force_acf_at_interval"] = acf
        metadata["maxwell_stress"] = {
            **asdict(maxwell), "sample_count": len(stress.sample_steps),
            "interval_plasma_periods": lag * dt / metadata["ion_plasma_period_s"],
            "maximum_abs_orbit_acf_at_interval": (
                float(np.nanmax(np.abs(acf))) if np.isfinite(acf).any() else None
            ),
        }
        full = stress.block_sample_counts == maxwell.samples_per_block
        if full.sum() >= 2:
            direct = stress.block_direct_force_N[full, :, None, :]
            arrays["maxwell_matched_direct_sd_between_blocks_N"] = direct[:, :, 0].std(axis=0, ddof=1)
            for name, estimates in (
                ("maxwell", stress.block_maxwell_force_N),
                ("screened_stress", stress.block_screened_force_N),
            ):
                arrays[f"{name}_sd_between_blocks_N"] = estimates[full].std(axis=0, ddof=1)
                paired = estimates[full] - direct
                arrays[f"{name}_paired_block_mean_delta_N"] = paired.mean(axis=0)
                arrays[f"{name}_paired_delta_sem_N"] = paired.std(axis=0, ddof=1) / np.sqrt(full.sum())
    return save_iteration_artifact(args.output / "structure", arrays, metadata)


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    for path in run(arguments()):
        print(path)
