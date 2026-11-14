"""Six-stage OpenDust simulation for one Bayesian-optimization evaluation."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import jax
import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

GRID_WORKFLOW_PATH = HERE.parent / "ChainRotationExperiment" / "workflow.py"
_GRID_SPEC = importlib.util.spec_from_file_location(
    "chain_rotation_grid_workflow_shared", GRID_WORKFLOW_PATH
)
assert _GRID_SPEC is not None and _GRID_SPEC.loader is not None
grid_workflow = importlib.util.module_from_spec(_GRID_SPEC)
sys.modules[_GRID_SPEC.name] = grid_workflow
_GRID_SPEC.loader.exec_module(grid_workflow)

from opendust_jax import (
    ArgonNullCollisionModel,
    ArgonPresheathPlasmaSI,
    ChargingSubcyclingConfig,
    CollisionSubcyclingConfig,
    DustParticleSI,
    OpenDustJAX,
    OutputConfig,
    PlaneDiagnosticConfig,
    PresheathEquilibrationConfig,
    QuadraticElectricFieldSI,
    SimulationConfigSI,
    prepare_presheath_background,
    presheath_preparation_speed_limit_m_s,
    recommend_main_timestep,
)
from opendust_jax.article_reproduction import (
    article_drift_mach,
    artifact_fingerprint,
    completed_artifact_matches,
    fit_required_field_constrained,
    save_iteration_artifact,
)
from opendust_jax.models import (
    BOLTZMANN_J_K,
    ELEMENTARY_CHARGE_C,
    EPSILON_0_F_M,
)


@dataclass(frozen=True)
class OptimizationConfig:
    output_dir: Path
    experimental_force_csv: Path
    temperature_bounds_eV: tuple[float, float]
    density_bounds_m3: tuple[float, float]
    initial_temperature_eV: float
    initial_density_m3: float
    max_evaluations: int
    minimum_evaluations_before_stopping: int
    low_improvement_probability: float
    consecutive_low_improvement: int
    slurm_wall_time_s: float
    initial_runtime_reserve_s: float
    runtime_multiplier: float
    shutdown_reserve_s: float
    inner_iterations: int
    particle_count: int
    bootstrap_replicates: int
    acquisition_candidates: int
    acquisition_fantasies: int
    pressure_Pa: float
    neutral_temperature_K: float
    ion_mass_kg: float
    dust_diameter_m: float
    dust_density_kg_m3: float
    gravity_m_s2: float
    initial_mach: float
    production_timestep_omega_pi: float
    duration_plasma_periods: float
    burn_in_plasma_periods: float
    radial_buffer_screening_lengths: float
    quadratic_upstream_extension_m: float
    quadratic_downstream_extension_m: float
    upstream_constant_screening_lengths: float
    downstream_constant_screening_lengths: float
    force_backend: str
    diagnostic_planes: tuple[str, ...]
    diagnostic_nx: int
    diagnostic_nz: int
    diagnostic_interval: int
    diagnostic_slice_screening_lengths: float
    step_chunk_size: int
    background_grid_spacing_screening_lengths: float
    background_density_tolerance: float
    background_flux_tolerance: float
    background_consecutive_blocks: int
    background_minimum_transit_times: float
    background_block_transit_times: float
    background_maximum_transit_times: float
    background_averaging_blocks: int
    background_minimum_samples_per_convergence_window: int
    base_seed: int

    @property
    def dust_radius_m(self) -> float:
        return 0.5 * self.dust_diameter_m

    @property
    def dust_mass_kg(self) -> float:
        return 4.0 * math.pi * self.dust_radius_m**3 * self.dust_density_kg_m3 / 3.0


@dataclass(frozen=True)
class PlasmaEvaluation:
    index: int
    electron_temperature_eV: float
    electron_temperature_K: float
    reference_density_m3: float
    seed: int
    name: str


@dataclass(frozen=True)
class OptimizationGeometry:
    particle_ids: np.ndarray
    laboratory_positions_m: np.ndarray
    simulation_positions_m: np.ndarray
    screening_length_m: float
    radius_m: float
    height_m: float
    chain_span_m: float
    maximum_radial_offset_m: float
    quadratic_z_min_m: float
    quadratic_z_max_m: float
    chain_midpoint_z_m: float


def load_config(path: Path) -> OptimizationConfig:
    raw = json.loads(path.read_text(encoding="utf-8"))
    base = path.resolve().parent
    for name in ("output_dir", "experimental_force_csv"):
        value = Path(raw[name]).expanduser()
        raw[name] = value.resolve() if value.is_absolute() else (base / value).resolve()
    for name in ("temperature_bounds_eV", "density_bounds_m3", "diagnostic_planes"):
        raw[name] = tuple(raw[name])
    config = OptimizationConfig(**raw)
    if config.inner_iterations != 6:
        raise ValueError("Bayesian workflow requires exactly six inner stages")
    if config.particle_count != 2**17:
        raise ValueError("production Bayesian workflow requires exactly 2^17 superions")
    if config.max_evaluations <= 0 or config.max_evaluations > 64:
        raise ValueError("max_evaluations must lie in [1, 64]")
    if config.force_backend not in {"cuda", "jax"}:
        raise ValueError("force_backend must be 'cuda' or 'jax'")
    if not 0.0 < config.burn_in_plasma_periods < config.duration_plasma_periods:
        raise ValueError("burn-in must be positive and shorter than duration")
    return config


def smoke_config(config: OptimizationConfig) -> OptimizationConfig:
    return replace(
        config,
        output_dir=config.output_dir / "smoke",
        max_evaluations=1,
        particle_count=64,
        bootstrap_replicates=32,
        acquisition_candidates=64,
        acquisition_fantasies=16,
        duration_plasma_periods=0.4,
        burn_in_plasma_periods=0.1,
        force_backend="jax",
        diagnostic_nx=9,
        diagnostic_nz=13,
        diagnostic_interval=1,
        step_chunk_size=1,
        background_grid_spacing_screening_lengths=0.5,
        background_density_tolerance=1.0,
        background_flux_tolerance=1.0,
        background_consecutive_blocks=1,
        background_minimum_transit_times=0.5,
        background_block_transit_times=0.05,
        background_maximum_transit_times=5.0,
        background_averaging_blocks=1,
        background_minimum_samples_per_convergence_window=1,
    )


def evaluation_case(
    config: OptimizationConfig, index: int, temperature_eV: float, density_m3: float
) -> PlasmaEvaluation:
    temperature_K = temperature_eV * ELEMENTARY_CHARGE_C / BOLTZMANN_J_K
    name = f"evaluation_{index:03d}_Te_{temperature_eV:.6g}eV_n_{density_m3:.6e}"
    return PlasmaEvaluation(
        index,
        temperature_eV,
        temperature_K,
        density_m3,
        config.base_seed + 1009 * index,
        name,
    )


def _read_coordinates(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"particle_id", "x_m", "y_m", "z_m"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(
                f"experimental CSV is missing coordinate columns: {sorted(missing)}"
            )
        for row in reader:
            rows.append(
                (
                    int(row["particle_id"]),
                    float(row["x_m"]),
                    float(row["y_m"]),
                    float(row["z_m"]),
                )
            )
    rows.sort(key=lambda row: row[3])
    identifiers = np.asarray([row[0] for row in rows], dtype=np.int64)
    positions = np.asarray([row[1:] for row in rows], dtype=np.float64)
    if not len(rows) or len(np.unique(identifiers)) != len(rows):
        raise ValueError(
            "experimental coordinates must be nonempty with unique particle_id"
        )
    return identifiers, positions


def build_geometry(
    config: OptimizationConfig, case: PlasmaEvaluation
) -> OptimizationGeometry:
    identifiers, laboratory = _read_coordinates(config.experimental_force_csv)
    screening = math.sqrt(
        EPSILON_0_F_M
        * BOLTZMANN_J_K
        * case.electron_temperature_K
        / (ELEMENTARY_CHARGE_C**2 * case.reference_density_m3)
    )
    simulation = laboratory.copy()
    simulation[:, :2] -= np.mean(simulation[:, :2], axis=0)
    radial = np.linalg.norm(simulation[:, :2], axis=1)
    span = float(np.ptp(laboratory[:, 2]))
    height = (
        span
        + config.quadratic_upstream_extension_m
        + config.quadratic_downstream_extension_m
        + (
            config.upstream_constant_screening_lengths
            + config.downstream_constant_screening_lengths
        )
        * screening
    )
    quadratic_min = (
        -0.5 * height + config.upstream_constant_screening_lengths * screening
    )
    top_z = quadratic_min + config.quadratic_upstream_extension_m
    simulation[:, 2] = top_z + laboratory[:, 2] - np.min(laboratory[:, 2])
    quadratic_max = float(simulation[-1, 2] + config.quadratic_downstream_extension_m)
    expected_max = (
        0.5 * height - config.downstream_constant_screening_lengths * screening
    )
    if not math.isclose(quadratic_max, expected_max, rel_tol=0.0, abs_tol=1.0e-14):
        raise RuntimeError("inconsistent axial-domain construction")
    radius = float(np.max(radial) + config.radial_buffer_screening_lengths * screening)
    return OptimizationGeometry(
        identifiers,
        laboratory,
        simulation,
        screening,
        radius,
        height,
        span,
        float(np.max(radial)),
        quadratic_min,
        quadratic_max,
        float(0.5 * (simulation[0, 2] + simulation[-1, 2])),
    )


def constant_field_for_mach(
    config: OptimizationConfig, case: PlasmaEvaluation
) -> float:
    def residual(field: float) -> float:
        return (
            article_drift_mach(
                field,
                pressure_Pa=config.pressure_Pa,
                neutral_temperature_K=config.neutral_temperature_K,
                electron_temperature_K=case.electron_temperature_K,
                ion_mass_kg=config.ion_mass_kg,
            )
            - config.initial_mach
        )

    lower, upper = 0.0, 1.0
    while residual(upper) < 0.0:
        upper *= 2.0
        if upper > 1.0e8:
            raise RuntimeError("could not bracket constant field for Mach 0.5")
    for _ in range(80):
        midpoint = 0.5 * (lower + upper)
        if residual(midpoint) < 0.0:
            lower = midpoint
        else:
            upper = midpoint
    return 0.5 * (lower + upper)


def evaluation_directory(config: OptimizationConfig, case: PlasmaEvaluation) -> Path:
    return config.output_dir / "evaluations" / case.name


def artifact_prefix(
    config: OptimizationConfig, case: PlasmaEvaluation, iteration: int
) -> Path:
    suffix = "constant" if iteration == 1 else "quadratic"
    return evaluation_directory(config, case) / f"stage_{iteration:02d}_{suffix}"


def read_stage(prefix: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    metadata = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
    with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as data:
        arrays = {name: np.asarray(data[name]) for name in data.files}
    return metadata, arrays


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage_field_and_state(
    config: OptimizationConfig,
    case: PlasmaEvaluation,
    geometry: OptimizationGeometry,
    iteration: int,
) -> tuple[
    QuadraticElectricFieldSI, float, np.ndarray, str | None, dict[str, Any] | None
]:
    dust_z = geometry.simulation_positions_m[:, 2]
    if iteration == 1:
        value = constant_field_for_mach(config, case)
        field = QuadraticElectricFieldSI(
            E0_V_m=value,
            z_min_m=geometry.quadratic_z_min_m,
            z_max_m=geometry.quadratic_z_max_m,
            minimum_vertex_z_m=geometry.chain_midpoint_z_m,
        )
        charge = -config.dust_mass_kg * config.gravity_m_s2 / value
        return field, config.initial_mach, np.full(len(dust_z), charge), None, None
    previous_metadata, previous = read_stage(
        artifact_prefix(config, case, iteration - 1)
    )
    fitted = fit_required_field_constrained(
        dust_z,
        previous["required_field_sim_V_m"],
        geometry.height_m,
        2,
        active_z_min_m=geometry.quadratic_z_min_m,
        active_z_max_m=geometry.quadratic_z_max_m,
        minimum_vertex_z_m=geometry.chain_midpoint_z_m,
    )
    field = fitted.field.to_simulation(
        geometry.height_m,
        z_min_m=geometry.quadratic_z_min_m,
        z_max_m=geometry.quadratic_z_max_m,
        minimum_vertex_z_m=geometry.chain_midpoint_z_m,
    )
    field.validate_for_domain(
        geometry.height_m, lowest_dust_z_m=float(geometry.simulation_positions_m[0, 2])
    )
    mach = article_drift_mach(
        abs(field.value_V_m(float(dust_z[0]))),
        pressure_Pa=config.pressure_Pa,
        neutral_temperature_K=config.neutral_temperature_K,
        electron_temperature_K=case.electron_temperature_K,
        ion_mass_kg=config.ion_mass_kg,
    )
    return (
        field,
        mach,
        previous["mean_charge_C"],
        previous_metadata["fingerprint"],
        asdict(fitted),
    )


def _safe_collision_configuration(plasma, collision_model):
    probability = 0.1
    failures = 0
    while failures <= 20:
        subcycling = CollisionSubcyclingConfig(
            maximum_candidate_probability=probability
        )
        recommendation = recommend_main_timestep(
            plasma, collision_model=collision_model, collision_subcycling=subcycling
        )
        try:
            collision_model.validate_timestep(float(recommendation.collision_dt_s))
            return subcycling, recommendation, failures
        except ValueError:
            probability *= 0.5
            failures += 1
    raise RuntimeError("could not resolve a safe null-collision timestep")


def run_stage(
    config: OptimizationConfig,
    case: PlasmaEvaluation,
    geometry: OptimizationGeometry,
    iteration: int,
) -> Path:
    started = time.monotonic()
    field, mach, initial_charges, parent, applied_fit = stage_field_and_state(
        config, case, geometry, iteration
    )
    dust_z = geometry.simulation_positions_m[:, 2]
    plasma = ArgonPresheathPlasmaSI(
        neutral_temperature_K=config.neutral_temperature_K,
        electron_temperature_K=case.electron_temperature_K,
        reference_density_m3=case.reference_density_m3,
        pressure_Pa=config.pressure_Pa,
        inlet_mach=mach,
        ion_mass_kg=config.ion_mass_kg,
        electric_field=field,
    )
    speed_limit = presheath_preparation_speed_limit_m_s(plasma)
    collision_model = ArgonNullCollisionModel(
        plasma, maximum_relative_speed_m_s=speed_limit
    )
    collision_subcycling, recommendation, collision_reductions = (
        _safe_collision_configuration(plasma, collision_model)
    )
    omega_pi = recommendation.ion_plasma_frequency_s
    plasma_period_s = 2.0 * math.pi / omega_pi
    dt_s = config.production_timestep_omega_pi / omega_pi
    steps = math.ceil(config.duration_plasma_periods * plasma_period_s / dt_s)
    burn_in_step = math.ceil(config.burn_in_plasma_periods * plasma_period_s / dt_s)
    volume = math.pi * geometry.radius_m**2 * geometry.height_m
    real_ions = case.reference_density_m3 * volume
    superion_weight = real_ions / config.particle_count
    input_field = np.asarray([field.value_V_m(float(value)) for value in dust_z])
    payload = {
        "config": {
            **asdict(config),
            "output_dir": str(config.output_dir),
            "experimental_force_csv": str(config.experimental_force_csv),
        },
        "experimental_sha256": _sha256(config.experimental_force_csv),
        "case": asdict(case),
        "geometry": {
            **asdict(geometry),
            "particle_ids": geometry.particle_ids.tolist(),
            "laboratory_positions_m": geometry.laboratory_positions_m.tolist(),
            "simulation_positions_m": geometry.simulation_positions_m.tolist(),
        },
        "iteration": iteration,
        "field": asdict(field),
        "mach": mach,
        "initial_charges_C": initial_charges.tolist(),
        "parent": parent,
        "dt_s": dt_s,
        "steps": steps,
        "burn_in_step": burn_in_step,
    }
    fingerprint = artifact_fingerprint(payload)
    prefix = artifact_prefix(config, case, iteration)
    if completed_artifact_matches(prefix, fingerprint):
        print(f"skip compatible completed stage: {prefix}", flush=True)
        return prefix

    common = {
        "radius_m": geometry.radius_m,
        "height_m": geometry.height_m,
        "particle_count": config.particle_count,
        "seed": case.seed + iteration,
        "force_backend": config.force_backend,
        "step_chunk_size": config.step_chunk_size,
    }
    preparation = SimulationConfigSI(
        steps=0,
        dt_s=recommendation.recommended_dt_s,
        collision_subcycling=collision_subcycling,
        **common,
    )
    background_prefix = prefix.with_name(prefix.name + "_presheath")
    print(
        f"preparing {case.name}, stage {iteration}/{config.inner_iterations}; "
        f"collision substeps={recommendation.collision_substeps}",
        flush=True,
    )
    background = prepare_presheath_background(
        plasma,
        preparation,
        PresheathEquilibrationConfig(
            output_prefix=background_prefix,
            grid_spacing_screening_lengths=config.background_grid_spacing_screening_lengths,
            density_tolerance=config.background_density_tolerance,
            flux_tolerance=config.background_flux_tolerance,
            consecutive_blocks=config.background_consecutive_blocks,
            minimum_transit_times=config.background_minimum_transit_times,
            block_transit_times=config.background_block_transit_times,
            maximum_transit_times=config.background_maximum_transit_times,
            averaging_blocks=config.background_averaging_blocks,
            source_block_size=min(4096, config.particle_count),
            minimum_samples_per_convergence_window=config.background_minimum_samples_per_convergence_window,
        ),
        collision_model=collision_model,
    )
    jax.block_until_ready(background.potential_V)
    dust = [
        DustParticleSI(
            position_m=tuple(map(float, position)),
            radius_m=config.dust_radius_m,
            initial_charge_C=float(charge),
            charge_mode="self_consistent",
        )
        for position, charge in zip(geometry.simulation_positions_m, initial_charges)
    ]
    production = SimulationConfigSI(
        steps=steps,
        dt_s=dt_s,
        collision_subcycling=collision_subcycling,
        charging_subcycling=ChargingSubcyclingConfig(),
        **common,
    )
    diagnostics = PlaneDiagnosticConfig(
        nx=config.diagnostic_nx,
        nz=config.diagnostic_nz,
        slice_thickness_m=config.diagnostic_slice_screening_lengths
        * geometry.screening_length_m,
        start_step=burn_in_step,
        interval=config.diagnostic_interval,
        output_prefix=prefix,
        planes=config.diagnostic_planes,
    )
    print(f"running {case.name}, stage {iteration}/6, Mach={mach:.6g}", flush=True)
    engine = OpenDustJAX(
        plasma,
        production,
        dust,
        background=background,
        collision_model=collision_model,
        diagnostics=diagnostics,
        output=OutputConfig(
            checkpoint_path=prefix.with_name(prefix.name + "_restart.npz")
        ),
    )
    result = engine.run()
    jax.block_until_ready(result.final_state.positions_m)
    summary = grid_workflow.summarize_result(
        result, burn_in_step, dt_s, input_field, config
    )
    next_fit = fit_required_field_constrained(
        dust_z,
        summary["required_field_sim_V_m"],
        geometry.height_m,
        2,
        active_z_min_m=geometry.quadratic_z_min_m,
        active_z_max_m=geometry.quadratic_z_max_m,
        minimum_vertex_z_m=geometry.chain_midpoint_z_m,
    )
    next_field = next_fit.field.to_simulation(
        geometry.height_m,
        z_min_m=geometry.quadratic_z_min_m,
        z_max_m=geometry.quadratic_z_max_m,
        minimum_vertex_z_m=geometry.chain_midpoint_z_m,
    )
    next_values = np.asarray([next_field.value_V_m(float(value)) for value in dust_z])
    relative_field_change = float(
        np.max(
            np.abs(next_values - input_field)
            / np.maximum(np.abs(input_field), np.finfo(float).tiny)
        )
    )
    orbit = np.asarray(result.dust_orbit_forces_N)
    collection = np.asarray(result.dust_collection_forces_N)
    dust_dust = np.asarray(result.dust_dust_forces_N)
    arrays = {
        **summary,
        "particle_ids": geometry.particle_ids,
        "laboratory_positions_m": geometry.laboratory_positions_m,
        "simulation_positions_m": geometry.simulation_positions_m,
        "input_field_sim_V_m": input_field,
        "times_s": np.asarray(result.times_s),
        "charge_history_C": np.asarray(result.dust_charges_C),
        "orbit_force_history_N": orbit,
        "collection_force_history_N": collection,
        "dust_dust_force_history_N": dust_dust,
        "external_force_history_N": np.asarray(result.dust_external_forces_N),
        "nonexternal_force_history_N": orbit + collection + dust_dust,
        "background_r_m": background.r_m,
        "background_z_m": background.z_m,
        "background_density_m3": background.density_m3,
        "background_axial_flux_m2_s": background.axial_flux_m2_s,
        "background_axial_velocity_m_s": background.axial_velocity_m_s,
    }
    metadata = {
        "status": "complete",
        "fingerprint": fingerprint,
        **payload,
        "applied_fit": applied_fit,
        "next_quadratic_fit": asdict(next_fit),
        "next_simulation_field": asdict(next_field),
        "relative_field_change": relative_field_change,
        "stage_duration_s": time.monotonic() - started,
        "screening_length_m": geometry.screening_length_m,
        "radius_m": geometry.radius_m,
        "height_m": geometry.height_m,
        "quadratic_z_min_m": geometry.quadratic_z_min_m,
        "quadratic_z_max_m": geometry.quadratic_z_max_m,
        "chain_midpoint_z_m": geometry.chain_midpoint_z_m,
        "particle_count": config.particle_count,
        "real_ion_count": real_ions,
        "superion_weight": superion_weight,
        "superion_charge_C": ELEMENTARY_CHARGE_C * superion_weight,
        "ion_plasma_frequency_s": omega_pi,
        "ion_plasma_period_s": plasma_period_s,
        "resolved_collision_substeps": engine.collision_substeps,
        "resolved_collision_dt_s": engine.collision_dt_s,
        "collision_probability_reductions": collision_reductions,
        "resolved_charging_substeps": engine.charging_substeps,
        "charge_sem_above_one_percent": bool(
            np.any(summary["relative_charge_sem"] > 0.01)
        ),
        "stationarity_warning": bool(
            any(
                np.any(value)
                for name, value in summary.items()
                if name.startswith("stationarity_warning_")
            )
        ),
    }
    save_iteration_artifact(prefix, arrays, metadata)
    print(
        f"completed {case.name} stage {iteration}/6 in {metadata['stage_duration_s']:.1f} s; "
        f"max dE/E={relative_field_change:.3%}",
        flush=True,
    )
    return prefix


def run_evaluation(
    config: OptimizationConfig, case: PlasmaEvaluation
) -> tuple[OptimizationGeometry, Path]:
    geometry = build_geometry(config, case)
    for iteration in range(1, config.inner_iterations + 1):
        run_stage(config, case, geometry, iteration)
    return geometry, artifact_prefix(config, case, config.inner_iterations)


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


__all__ = [
    "OptimizationConfig",
    "OptimizationGeometry",
    "PlasmaEvaluation",
    "artifact_prefix",
    "atomic_write_json",
    "build_geometry",
    "constant_field_for_mach",
    "evaluation_case",
    "evaluation_directory",
    "load_config",
    "read_stage",
    "run_evaluation",
    "run_stage",
    "smoke_config",
]
