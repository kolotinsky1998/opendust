"""OpenDust inner-field simulation for one Bayesian-optimization evaluation."""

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
    ExponentialElectricFieldSI,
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
from opendust_jax.substep_forces import SubstepOrbitForces
from opendust_jax.models import (
    BOLTZMANN_J_K,
    COULOMB_CONSTANT,
    ELECTRON_MASS_KG,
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
    vertical_mode: bool = False
    minimum_inner_iterations: int = 6
    electron_sticking_bounds: tuple[float, float] = (1.0, 1.0)
    initial_electron_sticking_probability: float = 1.0
    initial_field_relaxation: float = 1.0
    minimum_field_relaxation: float = 0.1
    maximum_field_relaxation: float = 1.0
    field_convergence_tolerance: float = 0.01
    field_convergence_consecutive: int = 2
    vertical_rms_acceptance: float = 0.02
    vertical_max_acceptance: float = 0.05
    validation_seed_offset: int = 1000003
    field_model: str = "quadratic"
    exponential_minimum_length_m: float = 0.2e-3
    exponential_maximum_length_m: float = 5.0e-3
    exponential_maximum_field_V_m: float = 1.0e4
    exponential_tail_minimum_sigma: float = 0.0
    confirmation_stage: bool = False
    initial_design: tuple[tuple[float, float, float], ...] = ()
    quadratic_vertex_region: str = "inside"
    quadratic_maximum_field_V_m: float = 1.0e4
    batch_mode: bool = False
    batch_size: int = 1
    sobol_initial_points: int = 0
    gp_evaluations: int = 0
    final_validation_count: int = 1
    combined_physical_vertical_objective: bool = False
    horizontal_objective_only: bool = False
    substep_orbit_forces: bool = False
    project_normal_xy: bool = False
    normalized_profile_objective: bool = False
    count_imported_in_budget: bool = True

    def evaluation_limit(self, imported_count: int) -> int:
        if self.count_imported_in_budget:
            return self.max_evaluations
        return self.max_evaluations + imported_count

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
    electron_sticking_probability: float = 1.0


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


VERTICAL_CONFIG_FIELDS = {
    "vertical_mode",
    "minimum_inner_iterations",
    "electron_sticking_bounds",
    "initial_electron_sticking_probability",
    "initial_field_relaxation",
    "minimum_field_relaxation",
    "maximum_field_relaxation",
    "field_convergence_tolerance",
    "field_convergence_consecutive",
    "vertical_rms_acceptance",
    "vertical_max_acceptance",
    "validation_seed_offset",
    "field_model",
    "exponential_minimum_length_m",
    "exponential_maximum_length_m",
    "exponential_maximum_field_V_m",
    "exponential_tail_minimum_sigma",
    "confirmation_stage",
    "initial_design",
    "quadratic_vertex_region",
    "quadratic_maximum_field_V_m",
    "batch_mode",
    "batch_size",
    "sobol_initial_points",
    "gp_evaluations",
    "final_validation_count",
    "combined_physical_vertical_objective",
    "horizontal_objective_only",
}


def config_payload(config: OptimizationConfig) -> dict[str, Any]:
    value = asdict(config)
    if config.count_imported_in_budget:
        value.pop("count_imported_in_budget")
    if not config.normalized_profile_objective:
        value.pop("normalized_profile_objective")
    if not config.project_normal_xy:
        value.pop("project_normal_xy")
    if not config.substep_orbit_forces:
        value.pop("substep_orbit_forces")
    if not config.horizontal_objective_only:
        # Preserve fingerprints of all pre-existing vertical workflows.
        value.pop("horizontal_objective_only", None)
    if not config.vertical_mode:
        for name in VERTICAL_CONFIG_FIELDS:
            value.pop(name, None)
    elif (
        config.field_model == "quadratic"
        and not config.confirmation_stage
        and not config.initial_design
    ):
        # Preserve fingerprints produced before the optional exponential mode.
        for name in (
            "field_model",
            "exponential_minimum_length_m",
            "exponential_maximum_length_m",
            "exponential_maximum_field_V_m",
            "exponential_tail_minimum_sigma",
            "confirmation_stage",
            "initial_design",
        ):
            value.pop(name, None)
    if not config.batch_mode:
        for name in (
            "quadratic_vertex_region",
            "quadratic_maximum_field_V_m",
            "batch_mode",
            "batch_size",
            "sobol_initial_points",
            "gp_evaluations",
            "final_validation_count",
            "combined_physical_vertical_objective",
            "horizontal_objective_only",
        ):
            value.pop(name, None)
    return value


def load_config(path: Path) -> OptimizationConfig:
    raw = json.loads(path.read_text(encoding="utf-8"))
    base = path.resolve().parent
    for name in ("output_dir", "experimental_force_csv"):
        value = Path(raw[name]).expanduser()
        raw[name] = value.resolve() if value.is_absolute() else (base / value).resolve()
    for name in (
        "temperature_bounds_eV",
        "density_bounds_m3",
        "diagnostic_planes",
        "electron_sticking_bounds",
    ):
        if name in raw:
            raw[name] = tuple(raw[name])
    if "initial_design" in raw:
        raw["initial_design"] = tuple(tuple(map(float, row)) for row in raw["initial_design"])
    config = OptimizationConfig(**raw)
    if config.normalized_profile_objective and not (
        config.horizontal_objective_only and config.project_normal_xy
    ):
        raise ValueError("normalized profiles require horizontal scoring and signed radial forces")
    if config.vertical_mode:
        if not 1 <= config.minimum_inner_iterations <= config.inner_iterations:
            raise ValueError("vertical workflow requires min stages <= max stages")
        if config.field_model == "constant":
            if config.minimum_inner_iterations != 4 or config.inner_iterations != 4:
                raise ValueError(
                    "constant-field workflow requires exactly four inner stages"
                )
        elif config.minimum_inner_iterations < 6 or config.inner_iterations > 12:
            raise ValueError("vertical workflow requires 6--12 inner stages")
        lower_s, upper_s = config.electron_sticking_bounds
        fixed_unit_sticking = lower_s == upper_s == 1.0
        if not (fixed_unit_sticking or 0.0 <= lower_s < upper_s <= 1.0):
            raise ValueError("electron sticking bounds must lie inside [0, 1]")
        if not lower_s <= config.initial_electron_sticking_probability <= upper_s:
            raise ValueError("initial electron sticking lies outside its bounds")
        if config.field_model not in {"constant", "quadratic", "exponential"}:
            raise ValueError(
                "field_model must be 'constant', 'quadratic' or 'exponential'"
            )
        if config.field_model == "exponential":
            if not 0.0 < config.exponential_minimum_length_m <= config.exponential_maximum_length_m:
                raise ValueError("invalid exponential length bounds")
            if config.exponential_maximum_field_V_m <= 0.0:
                raise ValueError("exponential maximum field must be positive")
            if config.exponential_tail_minimum_sigma < 0.0:
                raise ValueError("exponential tail safety sigma must be non-negative")
        if config.quadratic_vertex_region not in {"inside", "downstream"}:
            raise ValueError(
                "quadratic_vertex_region must be 'inside' or 'downstream'"
            )
        if config.quadratic_maximum_field_V_m <= 1.0:
            raise ValueError("quadratic maximum field must exceed 1 V/m")
    elif config.inner_iterations != 6:
        raise ValueError("legacy Bayesian workflow requires exactly six inner stages")
    supported_counts = (2**17, 2**18) if config.field_model == "constant" else (2**17,)
    if config.particle_count not in supported_counts:
        raise ValueError(
            f"supported production particle counts for {config.field_model!r}: {supported_counts}"
        )
    maximum_evaluations = 256 if config.batch_mode else 64
    if config.max_evaluations <= 0 or config.max_evaluations > maximum_evaluations:
        raise ValueError(
            f"max_evaluations must lie in [1, {maximum_evaluations}]"
        )
    if config.batch_mode:
        if config.batch_size != 3:
            raise ValueError("batch workflow requires exactly three workers")
        if config.sobol_initial_points <= 0 or config.sobol_initial_points % 3:
            raise ValueError("Sobol initial design must contain full batches of three")
        if config.gp_evaluations < 0 or config.gp_evaluations % 3:
            raise ValueError("GP evaluation count must contain full batches of three")
        if config.max_evaluations != config.sobol_initial_points + config.gp_evaluations:
            raise ValueError("max_evaluations must equal Sobol plus GP evaluations")
        if config.final_validation_count != 3:
            raise ValueError("batch workflow validates exactly three candidates")
    if config.force_backend not in {"cuda", "jax"}:
        raise ValueError("force_backend must be 'cuda' or 'jax'")
    if not 0.0 < config.burn_in_plasma_periods < config.duration_plasma_periods:
        raise ValueError("burn-in must be positive and shorter than duration")
    return config


def smoke_config(config: OptimizationConfig) -> OptimizationConfig:
    return replace(
        config,
        output_dir=config.output_dir / "smoke",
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
        inner_iterations=(4 if config.field_model == "constant" else 6),
        minimum_inner_iterations=(
            4
            if config.field_model == "constant"
            else (5 if config.field_model == "exponential" else 6)
        ),
        field_convergence_tolerance=(
            1.0 if config.field_model == "exponential" else config.field_convergence_tolerance
        ),
        batch_size=(3 if config.batch_mode else config.batch_size),
        sobol_initial_points=(3 if config.batch_mode else config.sobol_initial_points),
        gp_evaluations=0,
        max_evaluations=(3 if config.batch_mode else 1),
        final_validation_count=(3 if config.batch_mode else config.final_validation_count),
    )


def evaluation_case(
    config: OptimizationConfig,
    index: int,
    temperature_eV: float,
    density_m3: float,
    electron_sticking_probability: float | None = None,
) -> PlasmaEvaluation:
    sticking = (
        config.initial_electron_sticking_probability
        if electron_sticking_probability is None
        else float(electron_sticking_probability)
    )
    temperature_K = temperature_eV * ELEMENTARY_CHARGE_C / BOLTZMANN_J_K
    name = f"evaluation_{index:03d}_Te_{temperature_eV:.6g}eV_n_{density_m3:.6e}"
    if config.vertical_mode:
        name += f"_se_{sticking:.6g}"
    return PlasmaEvaluation(
        index,
        temperature_eV,
        temperature_K,
        density_m3,
        config.base_seed + 1009 * index,
        name,
        sticking,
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
    suffix = (
        "constant"
        if config.field_model == "constant" or iteration == 1
        else config.field_model
    )
    return evaluation_directory(config, case) / f"stage_{iteration:02d}_{suffix}"


def read_stage(prefix: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    metadata = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
    with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as data:
        arrays = {name: np.asarray(data[name]) for name in data.files}
    return metadata, arrays


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bootstrap_required_field(
    config: OptimizationConfig,
    case: PlasmaEvaluation,
    metadata: dict[str, Any],
    arrays: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, int]:
    """Estimate required-field means/covariance with shared moving blocks."""
    burn_in = int(metadata["burn_in_step"])
    charge = np.asarray(arrays["charge_history_C"][burn_in:], dtype=np.float64)
    force_z = np.asarray(
        arrays["nonexternal_force_history_N"][burn_in:, :, 2], dtype=np.float64
    )
    count = len(charge)
    if count < 4:
        raise ValueError("too few post-burn-in samples for field bootstrap")
    from bayesian_optimization import choose_block_length, moving_block_indices

    block_length = choose_block_length(charge, force_z)
    replicates = max(32, int(config.bootstrap_replicates))
    rng = np.random.default_rng(case.seed + 3571 * int(metadata["iteration"]))
    indices = moving_block_indices(count, block_length, replicates, rng)
    q_boot = np.mean(charge[indices], axis=1)
    f_boot = np.mean(force_z[indices], axis=1)
    weight = config.dust_mass_kg * config.gravity_m_s2
    required = -(weight + f_boot) / q_boot
    mean = -(weight + np.mean(force_z, axis=0)) / np.mean(charge, axis=0)
    covariance = np.cov(required, rowvar=False, ddof=1)
    return mean, covariance, block_length


def constant_field_for_mean_vertical_balance(
    config: OptimizationConfig,
    case: PlasmaEvaluation,
    metadata: dict[str, Any],
    arrays: dict[str, np.ndarray],
) -> tuple[QuadraticElectricFieldSI, dict[str, Any]]:
    """Return one constant field that cancels the chain-averaged vertical force.

    The ratio is formed after averaging force and charge over both time and dust
    particles.  This is deliberately different from averaging the eight
    particle-wise required fields: it enforces the requested condition
    ``mean_i(Fz_i) == 0`` exactly for the sampled charge and non-external force.
    """
    burn_in = int(metadata["burn_in_step"])
    charge = np.asarray(arrays["charge_history_C"][burn_in:], dtype=np.float64)
    nonexternal_z = np.asarray(
        arrays["nonexternal_force_history_N"][burn_in:, :, 2], dtype=np.float64
    )
    if len(charge) < 4:
        raise ValueError("too few post-burn-in samples for constant-field balance")
    mean_charge = float(np.mean(charge))
    if not math.isfinite(mean_charge) or abs(mean_charge) <= np.finfo(float).tiny:
        raise RuntimeError("mean dust charge is zero or non-finite")
    dust_weight = config.dust_mass_kg * config.gravity_m_s2
    mean_nonexternal = float(np.mean(nonexternal_z))
    target_value = -(dust_weight + mean_nonexternal) / mean_charge
    if not math.isfinite(target_value) or target_value <= 0.0:
        raise RuntimeError(
            f"mean-force balance produced a non-positive field: {target_value!r} V/m"
        )

    from bayesian_optimization import choose_block_length, moving_block_indices

    block_length = choose_block_length(charge, nonexternal_z)
    replicates = max(32, int(config.bootstrap_replicates))
    rng = np.random.default_rng(case.seed + 3571 * int(metadata["iteration"]))
    indices = moving_block_indices(len(charge), block_length, replicates, rng)
    charge_boot = np.mean(charge[indices], axis=(1, 2))
    force_boot = np.mean(nonexternal_z[indices], axis=(1, 2))
    field_boot = -(dust_weight + force_boot) / charge_boot
    field_std = float(np.std(field_boot, ddof=1))

    field = QuadraticElectricFieldSI(
        E0_V_m=target_value,
        alpha_V_m2=0.0,
        beta_V_m3=0.0,
        z_min_m=float(metadata["geometry"]["quadratic_z_min_m"]),
        z_max_m=float(metadata["geometry"]["quadratic_z_max_m"]),
    )
    details = {
        "method": "chain_mean_vertical_force_zero",
        "mean_charge_C": mean_charge,
        "mean_nonexternal_vertical_force_N": mean_nonexternal,
        "dust_weight_N": dust_weight,
        "target_constant_field_V_m": target_value,
        "target_constant_field_std_V_m": field_std,
        "bootstrap_block_length": block_length,
        "bootstrap_replicates": replicates,
        "predicted_chain_mean_vertical_force_N": float(
            mean_nonexternal + mean_charge * target_value + dust_weight
        ),
    }
    return field, details


def _field_from_dict(value: dict[str, Any]):
    if "E_infinity_V_m" in value:
        names = {
            "E_infinity_V_m",
            "amplitude_V_m",
            "length_m",
            "z_reference_m",
            "z_min_m",
            "z_max_m",
            "maximum_field_V_m",
            "minimum_length_m",
            "maximum_length_m",
        }
        return ExponentialElectricFieldSI(
            **{key: value[key] for key in names if key in value}
        )
    names = {
        "E0_V_m",
        "alpha_V_m2",
        "beta_V_m3",
        "z_min_m",
        "z_max_m",
        "enforce_presheath_constraints",
        "minimum_vertex_z_m",
        "vertex_region",
    }
    return QuadraticElectricFieldSI(**{key: value[key] for key in names if key in value})


def _quadratic_vertex_settings(
    config: OptimizationConfig, geometry: OptimizationGeometry
) -> tuple[float, str]:
    if config.quadratic_vertex_region == "downstream":
        return geometry.quadratic_z_max_m, "downstream"
    return geometry.chain_midpoint_z_m, "inside"


def _vertical_rms_and_uncertainty(
    arrays: dict[str, np.ndarray], config: OptimizationConfig
) -> tuple[float, float]:
    weight = config.dust_mass_kg * config.gravity_m_s2
    values = np.asarray(arrays["mean_total_force_N"][:, 2]) / weight
    sem = np.asarray(arrays["sem_total_force_N"][:, 2]) / weight
    rms = float(np.sqrt(np.mean(values**2)))
    uncertainty = float(np.sqrt(np.mean(sem**2) / len(sem)))
    return rms, uncertainty


def _relaxed_next_field(
    config: OptimizationConfig,
    case: PlasmaEvaluation,
    geometry: OptimizationGeometry,
    iteration: int,
    current_field,
    metadata: dict[str, Any],
    arrays: dict[str, np.ndarray],
) -> tuple[Any, dict[str, Any], np.ndarray, int]:
    dust_z = geometry.simulation_positions_m[:, 2]
    required, covariance, block_length = _bootstrap_required_field(
        config, case, metadata, arrays
    )
    tail_minimum_V_m = None
    if config.field_model == "exponential":
        tail_minimum_V_m = max(
            1.0,
            float(
                required[-1]
                + config.exponential_tail_minimum_sigma
                * math.sqrt(max(float(covariance[-1, -1]), 0.0))
            ),
        )
    if config.field_model == "exponential":
        from bayesian_optimization import fit_required_field_exponential

        fitted = fit_required_field_exponential(
            dust_z,
            required,
            active_z_min_m=geometry.quadratic_z_min_m,
            active_z_max_m=geometry.quadratic_z_max_m,
            z_reference_m=float(dust_z[0]),
            covariance_V2=covariance,
            minimum_length_m=config.exponential_minimum_length_m,
            maximum_length_m=config.exponential_maximum_length_m,
            maximum_field_V_m=config.exponential_maximum_field_V_m,
            minimum_value_at_z_m=float(dust_z[-1]),
            minimum_value_V_m=tail_minimum_V_m,
        )
        target = fitted.field
    else:
        vertex_minimum, vertex_region = _quadratic_vertex_settings(config, geometry)
        fitted = fit_required_field_constrained(
            dust_z,
            required,
            geometry.height_m,
            2,
            active_z_min_m=geometry.quadratic_z_min_m,
            active_z_max_m=geometry.quadratic_z_max_m,
            minimum_vertex_z_m=vertex_minimum,
            covariance_V2=covariance,
            vertex_region=vertex_region,
            maximum_field_V_m=config.quadratic_maximum_field_V_m,
        )
        target = fitted.field.to_simulation(
            geometry.height_m,
            z_min_m=geometry.quadratic_z_min_m,
            z_max_m=geometry.quadratic_z_max_m,
            minimum_vertex_z_m=vertex_minimum,
            vertex_region=vertex_region,
        )
    eta = float(config.initial_field_relaxation)
    reason = "initial relaxation"
    if iteration > 1:
        previous_metadata, previous_arrays = read_stage(
            artifact_prefix(config, case, iteration - 1)
        )
        eta = float(previous_metadata.get("next_field_relaxation", eta))
        current_rms, current_uncertainty = _vertical_rms_and_uncertainty(arrays, config)
        previous_rms, previous_uncertainty = _vertical_rms_and_uncertainty(
            previous_arrays, config
        )
        current_values = np.asarray([current_field.value_V_m(float(z)) for z in dust_z])
        older_field = _field_from_dict(previous_metadata["field"])
        older_values = np.asarray([older_field.value_V_m(float(z)) for z in dust_z])
        target_values = np.asarray([target.value_V_m(float(z)) for z in dust_z])
        oscillating = float((current_values - older_values) @ (target_values - current_values)) < 0.0
        significant = math.sqrt(current_uncertainty**2 + previous_uncertainty**2)
        if oscillating or current_rms > previous_rms + significant:
            eta = max(config.minimum_field_relaxation, 0.5 * eta)
            reason = "oscillation or significant worsening"
        elif current_rms < previous_rms - significant:
            eta = min(config.maximum_field_relaxation, 1.2 * eta)
            reason = "significant improvement"
        else:
            reason = "statistically unchanged"

    candidate = None
    attempted_eta = eta
    while attempted_eta >= config.minimum_field_relaxation - 1.0e-15:
        if config.field_model == "exponential":
            from bayesian_optimization import fit_required_field_exponential

            current_values = np.asarray(
                [current_field.value_V_m(float(z)) for z in dust_z]
            )
            target_values = np.asarray([target.value_V_m(float(z)) for z in dust_z])
            mixed = current_values + attempted_eta * (target_values - current_values)
            candidate_fit = fit_required_field_exponential(
                dust_z,
                mixed,
                active_z_min_m=geometry.quadratic_z_min_m,
                active_z_max_m=geometry.quadratic_z_max_m,
                z_reference_m=float(dust_z[0]),
                covariance_V2=covariance,
                minimum_length_m=config.exponential_minimum_length_m,
                maximum_length_m=config.exponential_maximum_length_m,
                maximum_field_V_m=config.exponential_maximum_field_V_m,
                minimum_value_at_z_m=float(dust_z[-1]),
                minimum_value_V_m=tail_minimum_V_m,
            )
            candidate = candidate_fit.field
        else:
            vertex_minimum, vertex_region = _quadratic_vertex_settings(
                config, geometry
            )
            if config.batch_mode:
                current_values = np.asarray(
                    [current_field.value_V_m(float(z)) for z in dust_z]
                )
                target_values = np.asarray(
                    [target.value_V_m(float(z)) for z in dust_z]
                )
                mixed = current_values + attempted_eta * (
                    target_values - current_values
                )
                candidate_fit = fit_required_field_constrained(
                    dust_z,
                    mixed,
                    geometry.height_m,
                    2,
                    active_z_min_m=geometry.quadratic_z_min_m,
                    active_z_max_m=geometry.quadratic_z_max_m,
                    minimum_vertex_z_m=vertex_minimum,
                    covariance_V2=covariance,
                    vertex_region=vertex_region,
                    maximum_field_V_m=config.quadratic_maximum_field_V_m,
                )
                candidate = candidate_fit.field.to_simulation(
                    geometry.height_m,
                    z_min_m=geometry.quadratic_z_min_m,
                    z_max_m=geometry.quadratic_z_max_m,
                    minimum_vertex_z_m=vertex_minimum,
                    vertex_region=vertex_region,
                )
            else:
                candidate = QuadraticElectricFieldSI(
                    E0_V_m=current_field.E0_V_m
                    + attempted_eta * (target.E0_V_m - current_field.E0_V_m),
                    alpha_V_m2=current_field.alpha_V_m2
                    + attempted_eta * (target.alpha_V_m2 - current_field.alpha_V_m2),
                    beta_V_m3=current_field.beta_V_m3
                    + attempted_eta * (target.beta_V_m3 - current_field.beta_V_m3),
                    z_min_m=geometry.quadratic_z_min_m,
                    z_max_m=geometry.quadratic_z_max_m,
                    minimum_vertex_z_m=vertex_minimum,
                    vertex_region=vertex_region,
                )
        try:
            candidate.validate_for_domain(
                geometry.height_m, lowest_dust_z_m=float(dust_z[0])
            )
            break
        except ValueError:
            candidate = None
            attempted_eta *= 0.5
    if candidate is None:
        raise RuntimeError("could not construct an admissible relaxed field")
    details = {
        "target_fit": asdict(fitted),
        "target_simulation_field": asdict(target),
        "required_field_mean_V_m": required.tolist(),
        "required_field_covariance_V2": covariance.tolist(),
        "bootstrap_block_length": block_length,
        "tail_minimum_field_V_m": tail_minimum_V_m,
        "tail_candidate_field_V_m": (
            None
            if config.field_model != "exponential"
            else candidate.value_V_m(float(dust_z[-1]))
        ),
        "relaxation": attempted_eta,
        "relaxation_reason": reason,
    }
    return candidate, details, covariance, block_length


def stage_field_and_state(
    config: OptimizationConfig,
    case: PlasmaEvaluation,
    geometry: OptimizationGeometry,
    iteration: int,
) -> tuple[
    Any, float, np.ndarray, str | None, dict[str, Any] | None
]:
    dust_z = geometry.simulation_positions_m[:, 2]
    if iteration == 1:
        value = constant_field_for_mach(config, case)
        vertex_minimum, vertex_region = _quadratic_vertex_settings(config, geometry)
        field = QuadraticElectricFieldSI(
            E0_V_m=value,
            z_min_m=geometry.quadratic_z_min_m,
            z_max_m=geometry.quadratic_z_max_m,
            minimum_vertex_z_m=vertex_minimum,
            vertex_region=vertex_region,
        )
        charge = -config.dust_mass_kg * config.gravity_m_s2 / value
        return field, config.initial_mach, np.full(len(dust_z), charge), None, None
    previous_metadata, previous = read_stage(
        artifact_prefix(config, case, iteration - 1)
    )
    if config.vertical_mode:
        field = _field_from_dict(previous_metadata["next_simulation_field"])
        field.validate_for_domain(
            geometry.height_m,
            lowest_dust_z_m=float(geometry.simulation_positions_m[0, 2]),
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
            previous_metadata.get("next_field_update"),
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


def _charging_current_histories(
    charge_history_C: np.ndarray,
    dt_s: float,
    config: OptimizationConfig,
    case: PlasmaEvaluation,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct electron and absorbed-ion charging currents.

    The electron current is evaluated directly from the charging law.  The ion
    current follows from dQ/dt = I_e + I_i; it therefore includes the exact net
    charge history while avoiding a larger JAX scan history.
    """
    charge = np.asarray(charge_history_C, dtype=np.float64)
    potential = COULOMB_CONSTANT * charge / config.dust_radius_m
    thermal_flux = case.reference_density_m3 * math.sqrt(
        BOLTZMANN_J_K * case.electron_temperature_K
        / (2.0 * math.pi * ELECTRON_MASS_KG)
    )
    electron_flux = thermal_flux * np.exp(
        ELEMENTARY_CHARGE_C * potential
        / (BOLTZMANN_J_K * case.electron_temperature_K)
    )
    area = 4.0 * math.pi * config.dust_radius_m**2
    electron_current = (
        -ELEMENTARY_CHARGE_C
        * case.electron_sticking_probability
        * electron_flux
        * area
    )
    net_current = np.gradient(charge, dt_s, axis=0, edge_order=1)
    return electron_current, net_current - electron_current


def run_stage(
    config: OptimizationConfig,
    case: PlasmaEvaluation,
    geometry: OptimizationGeometry,
    iteration: int,
    *,
    field_override=None,
    initial_charges_override: np.ndarray | None = None,
    parent_override: str | None = None,
    prefix_override: Path | None = None,
    seed_offset: int = 0,
    skip_field_update: bool = False,
) -> Path:
    started = time.monotonic()
    dust_z = geometry.simulation_positions_m[:, 2]
    if field_override is None:
        field, mach, initial_charges, parent, applied_fit = stage_field_and_state(
            config, case, geometry, iteration
        )
    else:
        field = field_override
        field.validate_for_domain(geometry.height_m, lowest_dust_z_m=float(dust_z[0]))
        mach = article_drift_mach(
            abs(field.value_V_m(float(dust_z[0]))),
            pressure_Pa=config.pressure_Pa,
            neutral_temperature_K=config.neutral_temperature_K,
            electron_temperature_K=case.electron_temperature_K,
            ion_mass_kg=config.ion_mass_kg,
        )
        if initial_charges_override is None:
            raise ValueError("field override requires initial charges")
        initial_charges = np.asarray(initial_charges_override, dtype=np.float64)
        parent = parent_override
        applied_fit = {"confirmation_stage": True}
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
            **config_payload(config),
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
        "confirmation_stage": bool(skip_field_update),
        "dt_s": dt_s,
        "steps": steps,
        "burn_in_step": burn_in_step,
    }
    fingerprint = artifact_fingerprint(payload)
    prefix = (
        artifact_prefix(config, case, iteration)
        if prefix_override is None
        else prefix_override
    )
    if completed_artifact_matches(prefix, fingerprint):
        print(f"skip compatible completed stage: {prefix}", flush=True)
        return prefix

    common = {
        "radius_m": geometry.radius_m,
        "height_m": geometry.height_m,
        "particle_count": config.particle_count,
        "seed": case.seed + iteration + seed_offset,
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
            electron_sticking_probability=case.electron_sticking_probability,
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
    print(
        f"running {case.name}, stage {iteration}/{config.inner_iterations}, "
        f"Mach={mach:.6g}",
        flush=True,
    )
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
    if config.substep_orbit_forces:
        observer = SubstepOrbitForces()
        result = engine.run(multirate_observer=observer)
        # The initial frame precedes the first impulse. Collection is already
        # accumulated by the integrator and remains a separate force history.
        orbit_history = np.concatenate([result.dust_orbit_forces_N[:1], *observer.chunks])
        if orbit_history.shape != result.dust_orbit_forces_N.shape or not np.isfinite(orbit_history).all():
            raise ValueError("invalid substep orbit force history")
        result = replace(result, dust_orbit_forces_N=orbit_history)
    else:
        result = engine.run()
    jax.block_until_ready(result.final_state.positions_m)
    summary = grid_workflow.summarize_result(
        result, burn_in_step, dt_s, input_field, config
    )
    orbit = np.asarray(result.dust_orbit_forces_N)
    collection = np.asarray(result.dust_collection_forces_N)
    dust_dust = np.asarray(result.dust_dust_forces_N)
    charge_history = np.asarray(result.dust_charges_C)
    electron_current, ion_current = _charging_current_histories(
        charge_history, dt_s, config, case
    )
    arrays = {
        **summary,
        "particle_ids": geometry.particle_ids,
        "laboratory_positions_m": geometry.laboratory_positions_m,
        "simulation_positions_m": geometry.simulation_positions_m,
        "input_field_sim_V_m": input_field,
        "times_s": np.asarray(result.times_s),
        "charge_history_C": charge_history,
        "electron_charging_current_A": electron_current,
        "ion_charging_current_A": ion_current,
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
    if skip_field_update:
        next_field = field
        next_update = None
        next_fit_value = None
        next_relaxation = 0.0
    elif config.vertical_mode and config.field_model == "constant":
        next_field, next_update = constant_field_for_mean_vertical_balance(
            config,
            case,
            payload,
            arrays,
        )
        next_fit_value = {
            "model": "constant",
            "E0_V_m": next_field.E0_V_m,
        }
        next_relaxation = 1.0
    elif config.vertical_mode:
        next_field, next_update, _, _ = _relaxed_next_field(
            config,
            case,
            geometry,
            iteration,
            field,
            payload,
            arrays,
        )
        next_fit_value = next_update["target_fit"]
        next_relaxation = float(next_update["relaxation"])
    else:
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
        next_fit_value = asdict(next_fit)
        next_update = None
        next_relaxation = 1.0
    next_values = np.asarray([next_field.value_V_m(float(value)) for value in dust_z])
    relative_field_change = float(
        np.max(
            np.abs(next_values - input_field)
            / np.maximum(np.abs(input_field), np.finfo(float).tiny)
        )
    )
    metadata = {
        "status": "complete",
        "fingerprint": fingerprint,
        **payload,
        "applied_fit": applied_fit,
        "next_quadratic_fit": next_fit_value,
        "next_field_fit": next_fit_value,
        "next_simulation_field": asdict(next_field),
        "next_field_update": next_update,
        "next_field_relaxation": next_relaxation,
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
        f"completed {case.name} stage {iteration}/{config.inner_iterations} "
        f"in {metadata['stage_duration_s']:.1f} s; "
        f"max dE/E={relative_field_change:.3%}",
        flush=True,
    )
    return prefix


def run_evaluation(
    config: OptimizationConfig, case: PlasmaEvaluation
) -> tuple[OptimizationGeometry, Path]:
    geometry = build_geometry(config, case)
    consecutive = 0
    final_iteration = config.inner_iterations
    converged = not config.vertical_mode
    for iteration in range(1, config.inner_iterations + 1):
        prefix = run_stage(config, case, geometry, iteration)
        metadata, _ = read_stage(prefix)
        if (
            config.vertical_mode
            and config.field_model != "constant"
            and iteration >= config.minimum_inner_iterations
        ):
            worsening = (
                (metadata.get("next_field_update") or {}).get("relaxation_reason")
                == "oscillation or significant worsening"
            )
            if (
                metadata["relative_field_change"] < config.field_convergence_tolerance
                and (not worsening or config.field_convergence_tolerance >= 1.0)
            ):
                consecutive += 1
            else:
                consecutive = 0
            if consecutive >= config.field_convergence_consecutive:
                final_iteration = iteration
                converged = True
                break
    if config.field_model == "constant":
        # This workflow is intentionally a fixed four-step self-consistency
        # iteration.  Completion means all four requested fields were sampled;
        # it does not impose an additional early-stop tolerance.
        final_iteration = config.inner_iterations
        converged = final_iteration == 4
    final_prefix = artifact_prefix(config, case, final_iteration)
    if config.confirmation_stage and converged:
        final_metadata, final_arrays = read_stage(final_prefix)
        confirmation_iteration = final_iteration + 1
        confirmation_prefix = evaluation_directory(config, case) / (
            f"stage_{confirmation_iteration:02d}_confirmation"
        )
        final_prefix = run_stage(
            config,
            case,
            geometry,
            confirmation_iteration,
            field_override=_field_from_dict(final_metadata["next_simulation_field"]),
            initial_charges_override=final_arrays["mean_charge_C"],
            parent_override=final_metadata["fingerprint"],
            prefix_override=confirmation_prefix,
            seed_offset=config.validation_seed_offset,
            skip_field_update=True,
        )
    manifest = {
        "status": "complete",
        "case": asdict(case),
        "final_iteration": final_iteration,
        "field_converged": converged,
        "consecutive_converged_updates": consecutive,
        "maximum_inner_iterations": config.inner_iterations,
        "confirmation_stage": bool(config.confirmation_stage and converged),
        "field_balance_method": (
            "chain_mean_vertical_force_zero"
            if config.field_model == "constant"
            else "particlewise_required_field_fit"
        ),
        "final_stage_prefix": final_prefix.name,
    }
    atomic_write_json(evaluation_directory(config, case) / "evaluation_manifest.json", manifest)
    return geometry, artifact_prefix(config, case, final_iteration)


def final_stage_prefix(config: OptimizationConfig, case: PlasmaEvaluation) -> Path:
    manifest_path = evaluation_directory(config, case) / "evaluation_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("final_stage_prefix"):
            return evaluation_directory(config, case) / manifest["final_stage_prefix"]
        return artifact_prefix(config, case, int(manifest["final_iteration"]))
    return artifact_prefix(config, case, config.inner_iterations)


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
    "constant_field_for_mean_vertical_balance",
    "constant_field_for_mach",
    "config_payload",
    "evaluation_case",
    "evaluation_directory",
    "final_stage_prefix",
    "load_config",
    "read_stage",
    "run_evaluation",
    "run_stage",
    "smoke_config",
]
