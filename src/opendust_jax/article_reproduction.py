"""Utilities for reproducing Phys. Rev. E 102, 043210 (2020).

The paper uses an axial coordinate opposite to the OpenDustJAX presheath
coordinate.  This module keeps that conversion explicit and centralizes the
force-balance and iteration bookkeeping used by the CUDA/Slurm workflow.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Literal, Mapping

import numpy as np
from scipy import optimize

from opendust_jax.models import (
    BOLTZMANN_J_K,
    ELEMENTARY_CHARGE_C,
    EPSILON_0_F_M,
    QuadraticElectricFieldSI,
    SimulationResult,
)


ARTICLE_ELECTRON_TEMPERATURE_K = 58_022.0
ARTICLE_ION_TEMPERATURE_K = 290.0
ARTICLE_REFERENCE_DENSITY_M3 = 1.0e14
ARTICLE_PRESSURE_PA = 19.9984
ARTICLE_ION_MASS_KG = 6.6335209e-26
ARTICLE_DUST_RADIUS_M = 4.445e-6
ARTICLE_DUST_MASS_KG = 5.56e-13
ARTICLE_DUST_Z_OVER_LAMBDA = (-1.94, -1.65, -1.37, -1.13, -0.89, -0.62, -0.33)


@dataclass(frozen=True)
class ArticleCase:
    name: str
    initial_mach: float
    constant_field_V_m: float
    seed: int


ARTICLE_CASES = (
    ArticleCase("case_I", 0.46, 4_790.0, 10_041),
    ArticleCase("case_II", 0.92, 16_000.0, 20_041),
    ArticleCase("case_III", 1.40, 32_500.0, 30_041),
)


@dataclass(frozen=True)
class PaperElectricField:
    """Polynomial coefficients in the paper's V/mm convention."""

    E0_V_mm: float
    alpha_V_mm2: float = 0.0
    beta_V_mm3: float = 0.0

    def value_V_mm(self, z_paper_mm: float | np.ndarray) -> float | np.ndarray:
        z = np.asarray(z_paper_mm)
        value = self.E0_V_mm + self.alpha_V_mm2 * z + self.beta_V_mm3 * z**2
        return float(value) if value.ndim == 0 else value

    def to_simulation(
        self,
        height_m: float,
        *,
        z_min_m: float | None = None,
        z_max_m: float | None = None,
        minimum_vertex_z_m: float | None = None,
        vertex_region: Literal["inside", "downstream"] = "inside",
        enforce_presheath_constraints: bool = True,
    ) -> QuadraticElectricFieldSI:
        """Convert ``E_paper(z_paper)`` to the opposite OpenDust coordinate."""
        e0 = 1.0e3 * self.E0_V_mm
        alpha = 1.0e6 * self.alpha_V_mm2
        beta = 1.0e9 * self.beta_V_mm3
        half_height = 0.5 * height_m
        return QuadraticElectricFieldSI(
            E0_V_m=-(e0 + alpha * half_height + beta * half_height**2),
            alpha_V_m2=alpha + 2.0 * beta * half_height,
            beta_V_m3=-beta,
            z_min_m=z_min_m,
            z_max_m=z_max_m,
            minimum_vertex_z_m=minimum_vertex_z_m,
            vertex_region=vertex_region,
            enforce_presheath_constraints=enforce_presheath_constraints,
        )

    @classmethod
    def from_simulation(
        cls, field: QuadraticElectricFieldSI, height_m: float
    ) -> "PaperElectricField":
        half_height = 0.5 * height_m
        beta = -field.beta_V_m3
        alpha = field.alpha_V_m2 - 2.0 * beta * half_height
        e0 = -field.E0_V_m - alpha * half_height - beta * half_height**2
        return cls(e0 / 1.0e3, alpha / 1.0e6, beta / 1.0e9)


@dataclass(frozen=True)
class ArticleReproductionConfig:
    output_dir: Path | str
    particle_count: int = 2**16
    iterations: int = 5
    production_timestep_omega_pi: float = 0.1
    duration_plasma_periods: float = 83.0
    burn_in_plasma_periods: float = 16.6
    radius_screening_lengths: float = 1.25
    height_screening_lengths: float = 5.0
    force_backend: Literal["cuda", "jax"] = "cuda"
    diagnostic_nx: int = 81
    diagnostic_nz: int = 161
    diagnostic_interval: int = 10
    step_chunk_size: int = 100
    background_grid_spacing_screening_lengths: float = 0.1
    background_density_tolerance: float = 0.02
    background_flux_tolerance: float = 0.02
    background_consecutive_blocks: int = 2
    background_minimum_transit_times: float = 4.0
    background_block_transit_times: float = 10.0
    background_maximum_transit_times: float = 140.0
    background_averaging_blocks: int = 10
    background_minimum_samples_per_convergence_window: int = 18
    smoke_project_invalid_fields: bool = False

    def __post_init__(self) -> None:
        if self.particle_count <= 0 or self.iterations < 2:
            raise ValueError(
                "particle_count must be positive and iterations at least two"
            )
        if (
            not math.isfinite(self.production_timestep_omega_pi)
            or self.production_timestep_omega_pi <= 0.0
        ):
            raise ValueError("production_timestep_omega_pi must be finite and positive")
        if not 0.0 < self.burn_in_plasma_periods < self.duration_plasma_periods:
            raise ValueError("burn-in must be positive and shorter than the run")
        if self.force_backend not in ("cuda", "jax"):
            raise ValueError("force_backend must be 'cuda' or 'jax'")
        if self.background_minimum_samples_per_convergence_window <= 0:
            raise ValueError(
                "background_minimum_samples_per_convergence_window must be positive"
            )


@dataclass(frozen=True)
class ArticleTimeGrid:
    ion_plasma_period_s: float
    duration_s: float
    outer_steps: int
    dt_s: float
    burn_in_step: int


def resolve_article_time_grid(
    config: ArticleReproductionConfig, ion_plasma_frequency_s: float
) -> ArticleTimeGrid:
    """Resolve the production grid at the configured fraction of 1/omega_pi."""
    if not math.isfinite(ion_plasma_frequency_s) or ion_plasma_frequency_s <= 0.0:
        raise ValueError("ion_plasma_frequency_s must be finite and positive")
    period_s = 2.0 * math.pi / ion_plasma_frequency_s
    requested_duration_s = config.duration_plasma_periods * period_s
    dt_s = config.production_timestep_omega_pi / ion_plasma_frequency_s
    outer_steps = math.ceil(requested_duration_s / dt_s)
    duration_s = outer_steps * dt_s
    burn_in_step = math.ceil(
        config.burn_in_plasma_periods * period_s / dt_s
    )
    return ArticleTimeGrid(
        period_s,
        duration_s,
        outer_steps,
        dt_s,
        burn_in_step,
    )


def paper_z_m(z_sim_m: float | np.ndarray, height_m: float) -> float | np.ndarray:
    value = 0.5 * height_m - np.asarray(z_sim_m)
    return float(value) if value.ndim == 0 else value


def simulation_z_m(z_paper_m: float | np.ndarray, height_m: float) -> float | np.ndarray:
    value = 0.5 * height_m - np.asarray(z_paper_m)
    return float(value) if value.ndim == 0 else value


def article_sound_speed_m_s(
    electron_temperature_K: float = ARTICLE_ELECTRON_TEMPERATURE_K,
    ion_mass_kg: float = ARTICLE_ION_MASS_KG,
) -> float:
    return math.sqrt(BOLTZMANN_J_K * electron_temperature_K / ion_mass_kg)


def article_drift_mach(
    electric_field_V_m: float,
    *,
    pressure_Pa: float = ARTICLE_PRESSURE_PA,
    neutral_temperature_K: float = ARTICLE_ION_TEMPERATURE_K,
    electron_temperature_K: float = ARTICLE_ELECTRON_TEMPERATURE_K,
    ion_mass_kg: float = ARTICLE_ION_MASS_KG,
    argon_polarizability_m3: float = 1.6411e-30,
    A_eV_minus_quarter: float = 2.6,
    paper_impact_parameter_scale: float = 0.77,
) -> float:
    """Evaluate Eq. (15), including the paper's polarization cross section.

    ``argon_polarizability_m3`` is the quoted polarizability volume.  It is
    converted to SI polarizability before evaluating ``a`` in Eq. (13).
    The final scale preserves the mixed eV/SI convention used for the paper's
    quoted ``A`` and reproduces its three tabulated constant-field E/N points
    to better than ten percent.
    """
    neutral_density = pressure_Pa / (BOLTZMANN_J_K * neutral_temperature_K)
    polarizability_si = 4.0 * math.pi * EPSILON_0_F_M * argon_polarizability_m3
    a_si = polarizability_si * ELEMENTARY_CHARGE_C**2 / (
        2.0 * (4.0 * math.pi * EPSILON_0_F_M) ** 2
    )
    A_si = A_eV_minus_quarter * ELEMENTARY_CHARGE_C ** (-0.25)
    b_ex_m = paper_impact_parameter_scale * A_si * (4.0 * a_si) ** 0.25
    mobility_factor = (
        8.0
        / (3.0 * ELEMENTARY_CHARGE_C)
        * math.sqrt(ion_mass_kg / math.pi)
        * math.pi
        * b_ex_m**2
    )
    thermal_term = 3.0 * BOLTZMANN_J_K * neutral_temperature_K / ion_mass_kg
    reduced_field = abs(electric_field_V_m) / neutral_density
    velocity_squared = math.sqrt(
        thermal_term**2
        + 3.0 * reduced_field**2 / (mobility_factor**2 * ion_mass_kg)
    ) - thermal_term
    return math.sqrt(max(velocity_squared, 0.0)) / article_sound_speed_m_s(
        electron_temperature_K, ion_mass_kg
    )


def fit_required_field(
    z_sim_m: np.ndarray,
    required_field_sim_V_m: np.ndarray,
    height_m: float,
    degree: Literal[1, 2],
) -> PaperElectricField:
    """Unweighted fit in paper coordinates and paper coefficient units."""
    z_paper_mm = np.asarray(paper_z_m(z_sim_m, height_m)) * 1.0e3
    field_paper_V_mm = -np.asarray(required_field_sim_V_m) / 1.0e3
    coefficients = np.polynomial.polynomial.polyfit(
        z_paper_mm, field_paper_V_mm, degree
    )
    if degree == 1:
        coefficients = np.append(coefficients, 0.0)
    return PaperElectricField(*map(float, coefficients))


@dataclass(frozen=True)
class ConstrainedFieldFit:
    """Unweighted field fit together with its admissibility diagnostics."""

    unconstrained_field: PaperElectricField
    field: PaperElectricField
    unconstrained_residual_sum_squares: float
    residual_sum_squares: float
    constraints_active: bool
    optimizer_success: bool
    fallback_used: bool
    optimizer_message: str


def fit_required_field_constrained(
    z_sim_m: np.ndarray,
    required_field_sim_V_m: np.ndarray,
    height_m: float,
    degree: Literal[1, 2],
    *,
    active_z_min_m: float,
    active_z_max_m: float,
    minimum_vertex_z_m: float | None = None,
    covariance_V2: np.ndarray | None = None,
    vertex_region: Literal["inside", "downstream"] = "inside",
    maximum_field_V_m: float | None = None,
) -> ConstrainedFieldFit:
    """Fit a field inside the strict presheath-admissible coefficient region.

    ``covariance_V2`` optionally supplies the covariance of the required-field
    estimates in SI units.  The legacy unweighted fit is unchanged when it is
    omitted.
    """
    if not active_z_min_m < active_z_max_m:
        raise ValueError("active_z_min_m must be smaller than active_z_max_m")
    z_paper_mm = np.asarray(paper_z_m(z_sim_m, height_m), dtype=np.float64) * 1.0e3
    target_V_mm = -np.asarray(required_field_sim_V_m, dtype=np.float64) / 1.0e3
    if z_paper_mm.shape != target_V_mm.shape or z_paper_mm.ndim != 1:
        raise ValueError("field-fit coordinates and values must be matching 1D arrays")
    if not np.all(np.isfinite(z_paper_mm)) or not np.all(np.isfinite(target_V_mm)):
        raise ValueError("field-fit inputs must be finite")
    precision = None
    if covariance_V2 is not None:
        covariance = np.asarray(covariance_V2, dtype=np.float64)
        if covariance.shape != (len(target_V_mm), len(target_V_mm)):
            raise ValueError("field covariance must have shape (particles, particles)")
        if not np.all(np.isfinite(covariance)):
            raise ValueError("field covariance must be finite")
        covariance = 0.5 * (covariance + covariance.T) / 1.0e6
        scale = max(float(np.max(np.diag(covariance))), np.finfo(float).tiny)
        covariance.flat[:: len(covariance) + 1] += 1.0e-9 * scale
        precision = np.linalg.pinv(covariance, rcond=1.0e-10)
    unconstrained = fit_required_field(
        np.asarray(z_sim_m, dtype=np.float64),
        np.asarray(required_field_sim_V_m, dtype=np.float64),
        height_m,
        degree,
    )

    def residual(field: PaperElectricField) -> float:
        error = np.asarray(field.value_V_mm(z_paper_mm)) - target_V_mm
        return float(error @ error if precision is None else error @ precision @ error)

    unconstrained_residual = residual(unconstrained)
    if degree == 1:
        if unconstrained.alpha_V_mm2 >= 0.0:
            applied = unconstrained
            active = False
        else:
            applied = PaperElectricField(float(np.mean(target_V_mm)), 0.0, 0.0)
            active = True
        applied.to_simulation(
            height_m,
            z_min_m=active_z_min_m,
            z_max_m=active_z_max_m,
        ).validate_for_domain(height_m, lowest_dust_z_m=active_z_min_m)
        return ConstrainedFieldFit(
            unconstrained,
            applied,
            unconstrained_residual,
            residual(applied),
            active,
            True,
            False,
            "closed-form nonnegative-slope fit",
        )

    if vertex_region not in {"inside", "downstream"}:
        raise ValueError("vertex_region must be 'inside' or 'downstream'")

    if degree == 2 and vertex_region == "downstream":
        covariance_si = None
        if covariance_V2 is not None:
            covariance_si = np.asarray(covariance_V2, dtype=np.float64)
            covariance_si = 0.5 * (covariance_si + covariance_si.T)
            scale = max(
                float(np.max(np.diag(covariance_si))), np.finfo(float).tiny
            )
            covariance_si.flat[:: len(covariance_si) + 1] += 1.0e-9 * scale
        precision_si = (
            np.eye(len(target_V_mm))
            if covariance_si is None
            else np.linalg.pinv(covariance_si, rcond=1.0e-10)
        )
        z = np.asarray(z_sim_m, dtype=np.float64)
        target = np.asarray(required_field_sim_V_m, dtype=np.float64)
        z_tail = float(active_z_max_m)
        interval_mm = (active_z_max_m - active_z_min_m) * 1.0e3
        maximum = (
            max(1.0e4, 2.0 * float(np.max(target)))
            if maximum_field_V_m is None
            else float(maximum_field_V_m)
        )
        if not math.isfinite(maximum) or maximum <= 1.0:
            raise ValueError("maximum_field_V_m must be finite and greater than 1")

        def simulation_field(parameters: np.ndarray) -> QuadraticElectricFieldSI:
            tail_value, slope_per_mm, curvature_per_mm2 = map(float, parameters)
            slope = slope_per_mm * 1.0e3
            curvature = curvature_per_mm2 * 1.0e6
            beta = -0.5 * curvature
            alpha = slope - 2.0 * beta * z_tail
            e0 = tail_value - alpha * z_tail - beta * z_tail**2
            return QuadraticElectricFieldSI(
                E0_V_m=e0,
                alpha_V_m2=alpha,
                beta_V_m3=beta,
                z_min_m=active_z_min_m,
                z_max_m=active_z_max_m,
                minimum_vertex_z_m=active_z_max_m,
                vertex_region="downstream",
            )

        def downstream_residual(parameters: np.ndarray) -> float:
            field = simulation_field(parameters)
            predicted = np.asarray([field.value_V_m(float(item)) for item in z])
            error = predicted - target
            return float(error @ precision_si @ error)

        slope_upper = max(1.0, 10.0 * maximum / max(interval_mm, 1.0e-9))
        curvature_upper = max(
            1.0,
            20.0 * maximum / max(interval_mm**2, 1.0e-18),
        )
        tail0 = float(np.clip(np.max(target), 1.0, maximum))
        start = np.asarray([tail0, 0.05 * slope_upper, 0.01 * curvature_upper])

        def inlet_positive(parameters: np.ndarray) -> float:
            return simulation_field(parameters).value_V_m(active_z_min_m) - 1.0

        candidates: list[np.ndarray] = []
        messages: list[str] = []
        for slope_fraction, curvature_fraction in (
            (0.0, 1.0e-8),
            (0.01, 0.001),
            (0.05, 0.01),
            (0.1, 0.05),
        ):
            initial = start.copy()
            initial[1] = slope_fraction * slope_upper
            initial[2] = max(1.0e-12, curvature_fraction * curvature_upper)
            result = optimize.minimize(
                downstream_residual,
                initial,
                method="SLSQP",
                bounds=(
                    (1.0, maximum),
                    (0.0, slope_upper),
                    (1.0e-12, curvature_upper),
                ),
                constraints=({"type": "ineq", "fun": inlet_positive},),
                options={"maxiter": 2000, "ftol": 1.0e-11},
            )
            messages.append(str(result.message))
            if np.all(np.isfinite(result.x)) and inlet_positive(result.x) >= -1.0e-6:
                candidates.append(np.asarray(result.x, dtype=np.float64))
        if not candidates:
            raise RuntimeError("downstream quadratic fit could not satisfy constraints")
        parameters = min(candidates, key=downstream_residual)
        applied_sim = simulation_field(parameters)
        applied_sim.validate_for_domain(height_m, lowest_dust_z_m=float(np.max(z)))
        applied = PaperElectricField.from_simulation(applied_sim, height_m)
        return ConstrainedFieldFit(
            unconstrained,
            applied,
            unconstrained_residual,
            downstream_residual(parameters),
            True,
            True,
            False,
            "; ".join(messages),
        )

    # In paper coordinates beta must be positive.  Parameterizing by the
    # paper-coordinate vertex makes the remaining strict shape constraints
    # simple bounds and avoids a fragile ratio constraint alpha/(2 beta).
    interval = active_z_max_m - active_z_min_m
    margin_m = max(1.0e-12, 1.0e-6 * interval)
    midpoint_m = 0.5 * (active_z_min_m + active_z_max_m)
    requested_vertex_min_m = (
        midpoint_m if minimum_vertex_z_m is None else minimum_vertex_z_m
    )
    if not active_z_min_m < requested_vertex_min_m < active_z_max_m:
        raise ValueError("minimum_vertex_z_m must lie inside the active interval")
    # A concave-down quadratic rises between both active endpoints only when
    # its maximum lies after the active-interval midpoint.  The custom dust
    # bound may be weaker, so enforce both parts of the presheath model here.
    vertex_sim_lower_m = max(requested_vertex_min_m, midpoint_m) + margin_m
    vertex_sim_upper_m = active_z_max_m - margin_m
    half_height_mm = 0.5 * height_m * 1.0e3
    vertex_paper_lower_mm = half_height_mm - vertex_sim_upper_m * 1.0e3
    vertex_paper_upper_mm = half_height_mm - vertex_sim_lower_m * 1.0e3
    beta_floor = 1.0e-9

    raw_beta = unconstrained.beta_V_mm3
    beta0 = max(raw_beta, beta_floor)
    if raw_beta > 0.0:
        vertex0 = -unconstrained.alpha_V_mm2 / (2.0 * raw_beta)
    else:
        vertex0 = 0.5 * (vertex_paper_lower_mm + vertex_paper_upper_mm)
    vertex0 = float(
        np.clip(vertex0, vertex_paper_lower_mm, vertex_paper_upper_mm)
    )
    alpha0 = -2.0 * beta0 * vertex0
    E00 = float(np.mean(target_V_mm - alpha0 * z_paper_mm - beta0 * z_paper_mm**2))
    initial = np.asarray([E00, beta0, vertex0], dtype=np.float64)

    def unpack(parameters: np.ndarray) -> PaperElectricField:
        E0, beta, vertex_paper_mm = map(float, parameters)
        return PaperElectricField(E0, -2.0 * beta * vertex_paper_mm, beta)

    def objective(parameters: np.ndarray) -> float:
        return residual(unpack(parameters))

    try:
        solution = optimize.minimize(
            objective,
            initial,
            method="L-BFGS-B",
            bounds=(
                (None, None),
                (beta_floor, None),
                (vertex_paper_lower_mm, vertex_paper_upper_mm),
            ),
        )
        valid_solution = bool(
            solution.success
            and np.all(np.isfinite(solution.x))
            and math.isfinite(float(solution.fun))
        )
        optimizer_message = str(solution.message)
    except Exception as error:
        solution = None
        valid_solution = False
        optimizer_message = f"optimizer raised {type(error).__name__}: {error}"

    applied = unpack(solution.x if valid_solution else initial)
    if valid_solution:
        try:
            applied.to_simulation(
                height_m,
                z_min_m=active_z_min_m,
                z_max_m=active_z_max_m,
                minimum_vertex_z_m=minimum_vertex_z_m,
            ).validate_for_domain(height_m, lowest_dust_z_m=active_z_min_m)
        except ValueError as error:
            valid_solution = False
            optimizer_message = f"optimizer returned an inadmissible field: {error}"
            applied = unpack(initial)
    fallback_used = not valid_solution
    applied.to_simulation(
        height_m,
        z_min_m=active_z_min_m,
        z_max_m=active_z_max_m,
        minimum_vertex_z_m=minimum_vertex_z_m,
    ).validate_for_domain(height_m, lowest_dust_z_m=active_z_min_m)
    raw_values = np.asarray(
        [
            unconstrained.E0_V_mm,
            unconstrained.alpha_V_mm2,
            unconstrained.beta_V_mm3,
        ]
    )
    applied_values = np.asarray(
        [applied.E0_V_mm, applied.alpha_V_mm2, applied.beta_V_mm3]
    )
    return ConstrainedFieldFit(
        unconstrained,
        applied,
        unconstrained_residual,
        residual(applied),
        not np.allclose(raw_values, applied_values, rtol=1.0e-10, atol=1.0e-12),
        valid_solution,
        fallback_used,
        optimizer_message,
    )


def required_field_V_m(
    mean_charge_C: np.ndarray,
    orbit_force_z_N: np.ndarray,
    collection_force_z_N: np.ndarray,
    dust_dust_force_z_N: np.ndarray,
    *,
    dust_mass_kg: float = ARTICLE_DUST_MASS_KG,
    gravity_m_s2: float = 9.81,
) -> np.ndarray:
    charge = np.asarray(mean_charge_C, dtype=np.float64)
    if np.any(charge == 0.0):
        raise ValueError("force balance is undefined for zero dust charge")
    other = (
        np.asarray(orbit_force_z_N)
        + np.asarray(collection_force_z_N)
        + np.asarray(dust_dust_force_z_N)
    )
    return -(dust_mass_kg * gravity_m_s2 + other) / charge


def normalized_force_imbalance(
    charge_C: np.ndarray,
    field_sim_V_m: np.ndarray,
    orbit_force_z_N: np.ndarray,
    collection_force_z_N: np.ndarray,
    dust_dust_force_z_N: np.ndarray,
    *,
    dust_mass_kg: float = ARTICLE_DUST_MASS_KG,
    gravity_m_s2: float = 9.81,
) -> np.ndarray:
    weight = dust_mass_kg * gravity_m_s2
    return (
        weight
        + np.asarray(orbit_force_z_N)
        + np.asarray(collection_force_z_N)
        + np.asarray(dust_dust_force_z_N)
        + np.asarray(charge_C) * np.asarray(field_sim_V_m)
    ) / weight


def summarize_production_result(
    result: SimulationResult,
    burn_in_step: int,
    field_sim_V_m: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute the iteration means/error bars and force-balance target."""
    if burn_in_step < 0 or burn_in_step >= len(result.times_s):
        raise ValueError("burn_in_step lies outside the production history")
    arrays = {
        "charge_C": np.asarray(result.dust_charges_C)[burn_in_step:],
        "orbit_z_N": np.asarray(result.dust_orbit_forces_N)[burn_in_step:, :, 2],
        "collection_z_N": np.asarray(result.dust_collection_forces_N)[burn_in_step:, :, 2],
        "dust_dust_z_N": np.asarray(result.dust_dust_forces_N)[burn_in_step:, :, 2],
    }
    summary: dict[str, np.ndarray] = {}
    for name, values in arrays.items():
        summary[f"mean_{name}"] = np.mean(values, axis=0)
        summary[f"std_{name}"] = np.std(values, axis=0, ddof=0)
    summary["required_field_sim_V_m"] = required_field_V_m(
        summary["mean_charge_C"],
        summary["mean_orbit_z_N"],
        summary["mean_collection_z_N"],
        summary["mean_dust_dust_z_N"],
    )
    summary["normalized_force_imbalance"] = normalized_force_imbalance(
        summary["mean_charge_C"],
        field_sim_V_m,
        summary["mean_orbit_z_N"],
        summary["mean_collection_z_N"],
        summary["mean_dust_dust_z_N"],
    )
    return summary


def artifact_fingerprint(payload: Mapping[str, Any]) -> str:
    def compatible(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {
                key: compatible(item)
                for key, item in value.items()
                if not (
                    (key == "minimum_vertex_z_m" and item is None)
                    or (key == "electron_sticking_probability" and item == 1.0)
                    or (key == "vertex_region" and item == "inside")
                )
            }
        if isinstance(value, (list, tuple)):
            return [compatible(item) for item in value]
        return value

    # The optional custom vertex bound was added after the original artifact
    # format.  Omitting its default preserves fingerprints of old grid runs.
    encoded = json.dumps(
        compatible(payload), sort_keys=True, separators=(",", ":"), default=str
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:24]


def save_iteration_artifact(
    prefix: Path | str,
    arrays: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> tuple[Path, Path]:
    """Atomically save a resumable NPZ+JSON stage pair."""
    base = Path(prefix).expanduser()
    base.parent.mkdir(parents=True, exist_ok=True)
    npz_path = base.with_suffix(".npz")
    json_path = base.with_suffix(".json")
    temporary_npz = npz_path.with_name(npz_path.name + ".tmp.npz")
    temporary_json = json_path.with_name(json_path.name + ".tmp")
    np.savez_compressed(temporary_npz, **{k: np.asarray(v) for k, v in arrays.items()})
    temporary_json.write_text(
        json.dumps({"format_version": 1, **dict(metadata)}, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    temporary_npz.replace(npz_path)
    temporary_json.replace(json_path)
    return npz_path, json_path


def completed_artifact_matches(prefix: Path | str, fingerprint: str) -> bool:
    base = Path(prefix).expanduser()
    npz_path, json_path = base.with_suffix(".npz"), base.with_suffix(".json")
    if not npz_path.is_file() or not json_path.is_file():
        return False
    try:
        metadata = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return metadata.get("status") == "complete" and metadata.get("fingerprint") == fingerprint


def config_as_metadata(config: ArticleReproductionConfig) -> dict[str, Any]:
    result = asdict(config)
    result["output_dir"] = str(result["output_dir"])
    return result


__all__ = [
    "ARTICLE_CASES",
    "ARTICLE_DUST_MASS_KG",
    "ARTICLE_DUST_RADIUS_M",
    "ARTICLE_DUST_Z_OVER_LAMBDA",
    "ARTICLE_ELECTRON_TEMPERATURE_K",
    "ARTICLE_ION_MASS_KG",
    "ARTICLE_ION_TEMPERATURE_K",
    "ARTICLE_PRESSURE_PA",
    "ARTICLE_REFERENCE_DENSITY_M3",
    "ArticleCase",
    "ArticleReproductionConfig",
    "ArticleTimeGrid",
    "ConstrainedFieldFit",
    "PaperElectricField",
    "article_drift_mach",
    "article_sound_speed_m_s",
    "artifact_fingerprint",
    "completed_artifact_matches",
    "config_as_metadata",
    "fit_required_field",
    "fit_required_field_constrained",
    "normalized_force_imbalance",
    "paper_z_m",
    "required_field_V_m",
    "resolve_article_time_grid",
    "save_iteration_artifact",
    "simulation_z_m",
    "summarize_production_result",
]
