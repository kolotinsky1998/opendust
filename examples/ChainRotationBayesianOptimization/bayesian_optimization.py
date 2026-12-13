"""Statistical objective and lightweight noisy Bayesian optimization tools."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import linalg, optimize, special, stats

from opendust_jax import ExponentialElectricFieldSI

REQUIRED_EXPERIMENT_COLUMNS = (
    "particle_id",
    "x_m",
    "y_m",
    "z_m",
    "F_tangential_N",
    "F_normal_N",
    "F_tangential_sigma_N",
    "F_normal_sigma_N",
)


@dataclass(frozen=True)
class ExperimentalForces:
    particle_ids: np.ndarray
    positions_m: np.ndarray
    tangential_force_N: np.ndarray
    normal_force_N: np.ndarray
    tangential_sigma_N: np.ndarray
    normal_sigma_N: np.ndarray

    @property
    def radii_m(self) -> np.ndarray:
        return np.linalg.norm(self.positions_m[:, :2], axis=1)

    @property
    def radial_directions(self) -> np.ndarray:
        radii = self.radii_m
        if np.any(radii <= 0.0):
            raise ValueError("all experimental particles must have nonzero radius")
        return self.positions_m[:, :2] / radii[:, None]

    @property
    def tangential_directions(self) -> np.ndarray:
        radial = self.radial_directions
        return np.column_stack((-radial[:, 1], radial[:, 0]))


@dataclass(frozen=True)
class ObjectiveResult:
    value: float
    variance: float
    tangential_component: float
    normal_component: float
    vertical_component: float
    radial_gradient_V_m2: float
    radial_gradient_std_V_m2: float
    block_length: int
    bootstrap_replicates: int
    vertical_rms_over_weight: float
    vertical_max_abs_over_weight: float
    vertical_ci_contains_zero: bool
    force_rows: tuple[dict[str, float | int], ...]
    horizontal_component: float
    horizontal_variance: float
    vertical_physical_component: float
    vertical_physical_variance: float
    vertical_rms_variance: float
    vertical_maximum_variance: float
    raw_horizontal_component: float | None = None


@dataclass(frozen=True)
class ExponentialFieldFit:
    field: ExponentialElectricFieldSI
    residual_sum_squares: float
    optimizer_success: bool
    optimizer_message: str


def load_experimental_forces(path: Path, *, project_normal_xy: bool = False) -> ExperimentalForces:
    rows: list[dict[str, str]] = []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = set(REQUIRED_EXPERIMENT_COLUMNS) - set(reader.fieldnames or ())
        if project_normal_xy:
            missing.update({"F_normal_x_N", "F_normal_y_N"} - set(reader.fieldnames or ()))
        if missing:
            raise ValueError(
                f"experimental force CSV is missing columns: {sorted(missing)}; "
                "use experiment2_marker13_mean_rotation_frame.csv, not rotation_summary.csv"
            )
        rows.extend(reader)
    if not rows:
        raise ValueError("experimental force CSV contains no particles")
    rows.sort(key=lambda row: float(row["z_m"]))
    identifiers = np.asarray([int(row["particle_id"]) for row in rows], dtype=np.int64)
    if len(np.unique(identifiers)) != len(identifiers):
        raise ValueError("experimental particle_id values must be unique")
    positions = np.asarray(
        [[float(row[name]) for name in ("x_m", "y_m", "z_m")] for row in rows],
        dtype=np.float64,
    )
    values = {
        name: np.asarray([float(row[name]) for row in rows], dtype=np.float64)
        for name in REQUIRED_EXPERIMENT_COLUMNS[4:]
    }
    if not all(np.all(np.isfinite(value)) for value in (positions, *values.values())):
        raise ValueError("experimental force data must be finite")
    if np.any(values["F_tangential_sigma_N"] <= 0.0) or np.any(
        values["F_normal_sigma_N"] <= 0.0
    ):
        raise ValueError("experimental 1-sigma uncertainties must be positive")
    radius = np.linalg.norm(positions[:, :2], axis=1)
    if np.any(radius <= 0.0):
        raise ValueError("all experimental particles must have nonzero radius")
    if project_normal_xy:
        normal_xy = np.array([[float(row["F_normal_x_N"]), float(row["F_normal_y_N"])]
                              for row in rows])
        if not np.isfinite(normal_xy).all():
            raise ValueError("experimental normal force components must be finite")
        values["F_normal_N"] = np.einsum("ij,ij->i", normal_xy, positions[:, :2] / radius[:, None])
    return ExperimentalForces(
        identifiers,
        positions,
        values["F_tangential_N"],
        values["F_normal_N"],
        values["F_tangential_sigma_N"],
        values["F_normal_sigma_N"],
    )


def project_xy_forces(
    force_history_N: np.ndarray, experiment: ExperimentalForces
) -> tuple[np.ndarray, np.ndarray]:
    force = np.asarray(force_history_N, dtype=np.float64)
    if force.ndim != 3 or force.shape[1:] != (len(experiment.particle_ids), 3):
        raise ValueError("force history must have shape (samples, particles, 3)")
    xy = force[:, :, :2]
    radial = np.einsum("tij,ij->ti", xy, experiment.radial_directions)
    tangential = np.einsum("tij,ij->ti", xy, experiment.tangential_directions)
    return tangential, radial


def _integrated_time_samples(values: np.ndarray) -> float:
    series = np.asarray(values, dtype=np.float64)
    series = series - np.mean(series)
    n = len(series)
    variance = float(series @ series)
    if n < 4 or variance <= np.finfo(float).tiny:
        return 0.5
    correlation = np.correlate(series, series, mode="full")[n - 1 :] / variance
    total = 0.5
    for lag in range(1, min(n // 2, 4096)):
        if correlation[lag] <= 0.0:
            break
        total += float(correlation[lag])
    return max(0.5, total)


def choose_block_length(*histories: np.ndarray) -> int:
    n = min(np.asarray(history).shape[0] for history in histories)
    maximum_tau = 0.5
    for history in histories:
        values = np.asarray(history, dtype=np.float64).reshape(n, -1)
        for column in range(values.shape[1]):
            maximum_tau = max(maximum_tau, _integrated_time_samples(values[:, column]))
    return min(max(1, math.ceil(2.0 * maximum_tau)), max(1, n // 4))


def moving_block_indices(
    sample_count: int, block_length: int, replicates: int, rng: np.random.Generator
) -> np.ndarray:
    if sample_count <= 0 or block_length <= 0 or replicates <= 0:
        raise ValueError("bootstrap dimensions must be positive")
    blocks = math.ceil(sample_count / block_length)
    starts = rng.integers(0, sample_count, size=(replicates, blocks))
    offsets = np.arange(block_length)
    return ((starts[:, :, None] + offsets) % sample_count).reshape(replicates, -1)[
        :, :sample_count
    ]


def fit_radial_gradient(
    simulated_normal_N: np.ndarray,
    mean_charge_C: np.ndarray,
    radii_m: np.ndarray,
    experimental_normal_N: np.ndarray,
    experimental_variance_N2: np.ndarray,
    simulated_normal_variance_N2: np.ndarray,
    charge_variance_C2: np.ndarray,
    force_charge_covariance_NC: np.ndarray,
    *,
    iterations: int = 20,
) -> tuple[float, np.ndarray]:
    simulated = np.asarray(simulated_normal_N, dtype=np.float64)
    charge = np.asarray(mean_charge_C, dtype=np.float64)
    radii = np.asarray(radii_m, dtype=np.float64)
    target = np.asarray(experimental_normal_N, dtype=np.float64)
    base_variance = np.asarray(experimental_variance_N2, dtype=np.float64) + np.asarray(
        simulated_normal_variance_N2, dtype=np.float64
    )
    charge_variance = np.asarray(charge_variance_C2, dtype=np.float64)
    covariance = np.asarray(force_charge_covariance_NC, dtype=np.float64)
    design = charge * radii
    floor = max(float(np.max(base_variance)) * 1.0e-12, np.finfo(float).tiny)
    variance = np.maximum(base_variance, floor)
    gradient = 0.0
    for _ in range(iterations):
        weights = 1.0 / variance
        denominator = float(np.sum(weights * design**2))
        if denominator <= np.finfo(float).tiny:
            raise ValueError("radial-field gradient is undefined for zero Q*r")
        updated = float(np.sum(weights * design * (target - simulated)) / denominator)
        variance = np.maximum(
            base_variance
            + (updated * radii) ** 2 * charge_variance
            + 2.0 * updated * radii * covariance,
            floor,
        )
        if math.isclose(updated, gradient, rel_tol=1.0e-10, abs_tol=1.0e-12):
            gradient = updated
            break
        gradient = updated
    return gradient, variance


def fit_required_field_exponential(
    z_m: np.ndarray,
    required_field_V_m: np.ndarray,
    *,
    active_z_min_m: float,
    active_z_max_m: float,
    z_reference_m: float,
    covariance_V2: np.ndarray | None = None,
    minimum_length_m: float = 0.2e-3,
    maximum_length_m: float = 5.0e-3,
    maximum_field_V_m: float = 1.0e4,
    minimum_value_at_z_m: float | None = None,
    minimum_value_V_m: float | None = None,
) -> ExponentialFieldFit:
    """Fit a positive, increasing, concave-down clamped exponential field."""
    z = np.asarray(z_m, dtype=np.float64)
    target = np.asarray(required_field_V_m, dtype=np.float64)
    if z.ndim != 1 or z.shape != target.shape or len(z) < 3:
        raise ValueError("exponential field fit requires matching 1D arrays")
    if not active_z_min_m < z_reference_m < active_z_max_m:
        raise ValueError("z_reference_m must lie inside the active interval")
    if not 0.0 < minimum_length_m <= maximum_length_m:
        raise ValueError("invalid exponential length bounds")
    if not np.all(np.isfinite(z)) or not np.all(np.isfinite(target)):
        raise ValueError("exponential field fit inputs must be finite")
    if (minimum_value_at_z_m is None) != (minimum_value_V_m is None):
        raise ValueError("tail constraint requires both its coordinate and value")
    if minimum_value_at_z_m is not None:
        if not z_reference_m <= minimum_value_at_z_m < active_z_max_m:
            raise ValueError("tail constraint must lie between reference and active end")
        if not math.isfinite(minimum_value_V_m) or minimum_value_V_m <= 0.0:
            raise ValueError("tail minimum field must be finite and positive")
    precision = np.eye(len(z))
    if covariance_V2 is not None:
        covariance = np.asarray(covariance_V2, dtype=np.float64)
        if covariance.shape != (len(z), len(z)) or not np.all(np.isfinite(covariance)):
            raise ValueError("field covariance must be finite with shape (n,n)")
        covariance = 0.5 * (covariance + covariance.T)
        scale = max(float(np.max(np.diag(covariance))), np.finfo(float).tiny)
        covariance.flat[:: len(covariance) + 1] += 1.0e-9 * scale
        precision = np.linalg.pinv(covariance, rcond=1.0e-10)

    def unpack(parameters: np.ndarray) -> ExponentialElectricFieldSI:
        lower_value, upper_value, log_length = map(float, parameters)
        length = min(
            max(math.exp(log_length), minimum_length_m), maximum_length_m
        )
        f_min = math.exp(-(active_z_min_m - z_reference_m) / length)
        f_max = math.exp(-(active_z_max_m - z_reference_m) / length)
        amplitude = (upper_value - lower_value) / (f_min - f_max)
        asymptote = lower_value + amplitude * f_min
        return ExponentialElectricFieldSI(
            E_infinity_V_m=asymptote,
            amplitude_V_m=amplitude,
            length_m=length,
            z_reference_m=z_reference_m,
            z_min_m=active_z_min_m,
            z_max_m=active_z_max_m,
            maximum_field_V_m=maximum_field_V_m,
            minimum_length_m=minimum_length_m,
            maximum_length_m=maximum_length_m,
        )

    def residual(parameters: np.ndarray) -> float:
        try:
            field = unpack(parameters)
            predicted = np.asarray([field.value_V_m(float(value)) for value in z])
        except (ValueError, OverflowError):
            return 1.0e100
        error = predicted - target
        return float(error @ precision @ error)

    low = max(1.0, min(float(np.min(target)), 0.9 * maximum_field_V_m))
    high = min(max(float(np.max(target)), low + 1.0), maximum_field_V_m)
    initial_length = min(max(1.0e-3, minimum_length_m), maximum_length_m)
    if minimum_value_at_z_m is not None:
        f_min = math.exp(-(active_z_min_m - z_reference_m) / initial_length)
        f_max = math.exp(-(active_z_max_m - z_reference_m) / initial_length)
        f_tail = math.exp(-(minimum_value_at_z_m - z_reference_m) / initial_length)
        fraction = (f_min - f_tail) / (f_min - f_max)
        needed_high = low + (minimum_value_V_m - low) / max(fraction, 1.0e-12)
        high = max(high, needed_high + 1.0e-6)
        if high > maximum_field_V_m:
            raise ValueError("tail minimum cannot be reached below maximum field")
    initial = np.asarray([low, high, math.log(initial_length)])
    epsilon = max(1.0e-3, 1.0e-7 * maximum_field_V_m)
    constraints: list[dict[str, Any]] = [
        {"type": "ineq", "fun": lambda p: p[1] - p[0] - epsilon}
    ]
    if minimum_value_at_z_m is not None:
        def tail_constraint(parameters: np.ndarray) -> float:
            try:
                return (
                    unpack(parameters).value_V_m(minimum_value_at_z_m)
                    - minimum_value_V_m
                )
            except (ValueError, OverflowError):
                return -1.0e100

        constraints.append(
            {
                "type": "ineq",
                "fun": tail_constraint,
            }
        )
    candidates = [initial]
    results = []
    for length in (initial_length, minimum_length_m, maximum_length_m):
        start = initial.copy()
        start[2] = math.log(length)
        result = optimize.minimize(
            residual,
            start,
            method="SLSQP",
            bounds=(
                (epsilon, maximum_field_V_m - epsilon),
                (2.0 * epsilon, maximum_field_V_m),
                (math.log(minimum_length_m), math.log(maximum_length_m)),
            ),
            constraints=tuple(constraints),
            options={"maxiter": 2000, "ftol": 1.0e-11},
        )
        results.append(result)
        if np.all(np.isfinite(result.x)):
            candidates.append(np.asarray(result.x))

    def admissible(parameters: np.ndarray) -> bool:
        try:
            field = unpack(parameters)
        except (ValueError, OverflowError):
            return False
        if minimum_value_at_z_m is not None and field.value_V_m(
            minimum_value_at_z_m
        ) < minimum_value_V_m - 1.0e-6:
            return False
        return True

    feasible = [candidate for candidate in candidates if admissible(candidate)]
    if not feasible:
        raise RuntimeError("exponential fit could not satisfy its tail constraint")
    parameters = min(feasible, key=residual)
    result = min(results, key=lambda item: residual(item.x))
    field = unpack(parameters)
    field.validate_for_domain(
        max(abs(active_z_min_m), abs(active_z_max_m)) * 2.0 + 1.0e-12
    )
    return ExponentialFieldFit(
        field=field,
        residual_sum_squares=residual(parameters),
        optimizer_success=bool(result.success or admissible(parameters)),
        optimizer_message=str(result.message),
    )


def normalized_profile_scores(
    tangential: np.ndarray,
    normal: np.ndarray,
    charge: np.ndarray,
    experiment: ExperimentalForces,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit one G per sample and normalize each residual by its target profile."""
    phi_target = experiment.tangential_force_N
    radial_target = experiment.normal_force_N
    phi_norm_sq = phi_target @ phi_target
    radial_norm_sq = radial_target @ radial_target
    design = charge * experiment.radii_m
    denominator = np.sum(design**2, axis=1)
    if phi_norm_sq <= 0 or radial_norm_sq <= 0 or np.any(denominator <= 0):
        raise ValueError("normalized profiles require nonzero force norms and Q*r")
    gradients = np.sum(design * (radial_target - normal), axis=1) / denominator
    fitted = normal + gradients[:, None] * design
    phi = np.sum((tangential - phi_target) ** 2, axis=1) / phi_norm_sq
    radial = np.sum((fitted - radial_target) ** 2, axis=1) / radial_norm_sq
    return phi, radial, fitted, gradients


def evaluate_force_objective(
    force_history_N: np.ndarray,
    charge_history_C: np.ndarray,
    experiment: ExperimentalForces,
    *,
    vertical_force_history_N: np.ndarray | None = None,
    dust_weight_N: float | None = None,
    physical_vertical_objective: bool = False,
    horizontal_objective_only: bool = False,
    normalized_profile_objective: bool = False,
    bootstrap_replicates: int = 1000,
    seed: int = 0,
) -> ObjectiveResult:
    force = np.asarray(force_history_N, dtype=np.float64)
    charge = np.asarray(charge_history_C, dtype=np.float64)
    if charge.shape != force.shape[:2]:
        raise ValueError("charge history must match force samples and particles")
    tangential, normal = project_xy_forces(force, experiment)
    vertical = None
    if vertical_force_history_N is not None:
        vertical = np.asarray(vertical_force_history_N, dtype=np.float64)
        if vertical.shape != charge.shape:
            raise ValueError("vertical force history must match charge history")
        if dust_weight_N is None or not math.isfinite(dust_weight_N) or dust_weight_N <= 0:
            raise ValueError("positive dust_weight_N is required with vertical forces")
    block_length = choose_block_length(
        tangential, normal, charge, *(() if vertical is None or horizontal_objective_only else (vertical,))
    )
    rng = np.random.default_rng(seed)
    indices = moving_block_indices(len(force), block_length, bootstrap_replicates, rng)
    tangential_boot = np.mean(tangential[indices], axis=1)
    normal_boot = np.mean(normal[indices], axis=1)
    charge_boot = np.mean(charge[indices], axis=1)
    vertical_boot = None
    if vertical is not None:
        vertical_indices = indices
        if horizontal_objective_only:
            # Vertical diagnostics may have their own, longer correlation time.
            vertical_indices = moving_block_indices(
                len(force), choose_block_length(vertical), bootstrap_replicates,
                np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0]),
            )
        vertical_boot = np.mean(vertical[vertical_indices], axis=1)
    tangential_mean = np.mean(tangential, axis=0)
    normal_mean = np.mean(normal, axis=0)
    charge_mean = np.mean(charge, axis=0)
    tangential_variance = np.var(tangential_boot, axis=0, ddof=1)
    normal_variance = np.var(normal_boot, axis=0, ddof=1)
    charge_variance = np.var(charge_boot, axis=0, ddof=1)
    if vertical is None:
        vertical_mean = np.zeros(charge.shape[1])
        vertical_variance = np.ones(charge.shape[1])
        vertical_component = 0.0
        vertical_rms = 0.0
        vertical_maximum = 0.0
        vertical_contains_zero = True
    else:
        vertical_mean = np.mean(vertical, axis=0)
        vertical_variance = np.maximum(
            np.var(vertical_boot, axis=0, ddof=1),
            (1.0e-8 * float(dust_weight_N)) ** 2,
        )
        statistical_vertical_component = 0.5 * float(
            np.mean(vertical_mean**2 / vertical_variance)
        )
        physical_vertical_component = 0.5 * float(
            np.mean((vertical_mean / (0.02 * float(dust_weight_N))) ** 2)
        )
        vertical_component = (
            physical_vertical_component
            if physical_vertical_objective
            else statistical_vertical_component
        )
        normalized_vertical = vertical_mean / float(dust_weight_N)
        vertical_rms = float(np.sqrt(np.mean(normalized_vertical**2)))
        vertical_maximum = float(np.max(np.abs(normalized_vertical)))
        vertical_contains_zero = bool(
            np.all(np.abs(vertical_mean) <= 1.96 * np.sqrt(vertical_variance))
        )
    objectives = np.empty(bootstrap_replicates)
    horizontal_objectives = np.empty(bootstrap_replicates)
    physical_vertical_objectives = np.zeros(bootstrap_replicates)
    vertical_rms_bootstrap = np.zeros(bootstrap_replicates)
    vertical_maximum_bootstrap = np.zeros(bootstrap_replicates)
    raw_horizontal_component = None
    if normalized_profile_objective:
        # Row zero is the measured mean. All other rows are joint block
        # resamples of ion forces and charges, with the experiment held fixed.
        phi, radial, fitted, gradients = normalized_profile_scores(
            np.vstack((tangential_mean, tangential_boot)),
            np.vstack((normal_mean, normal_boot)),
            np.vstack((charge_mean, charge_boot)),
            experiment,
        )
        gradient = float(gradients[0])
        gradients = gradients[1:]
        corrected_normal = fitted[0]
        corrected_normal_boot = fitted[1:]
        raw_horizontal_component = float((phi[0] + radial[0]) / 2)
        # Subtract the estimated bias of each fitted score, keeping negative
        # estimates. The constant shift leaves bootstrap variance unchanged.
        tangential_component = float(2 * phi[0] - phi[1:].mean())
        normal_component = float(2 * radial[0] - radial[1:].mean())
        horizontal_objectives = (phi[1:] + radial[1:]) / 2
    else:
        force_charge_covariance = np.asarray(
            [
                np.cov(normal_boot[:, i], charge_boot[:, i], ddof=1)[0, 1]
                for i in range(charge.shape[1])
            ]
        )
        gradient, corrected_variance = fit_radial_gradient(
            normal_mean,
            charge_mean,
            experiment.radii_m,
            experiment.normal_force_N,
            experiment.normal_sigma_N**2,
            normal_variance,
            charge_variance,
            force_charge_covariance,
        )
        tangential_denominator = np.maximum(
            tangential_variance + experiment.tangential_sigma_N**2,
            np.finfo(float).tiny,
        )
        corrected_normal = normal_mean + charge_mean * gradient * experiment.radii_m
        tangential_component = 0.5 * float(
            np.mean(
                (tangential_mean - experiment.tangential_force_N) ** 2
                / tangential_denominator
            )
        )
        normal_component = 0.5 * float(
            np.mean(
                (corrected_normal - experiment.normal_force_N) ** 2 / corrected_variance
            )
        )

        # A shared radial perturbation correlates the two experimental force
        # components for each particle, exactly as in the trajectory analysis.
        experimental_standard = rng.normal(size=(bootstrap_replicates, charge.shape[1]))
        experimental_tangential = (
            experiment.tangential_force_N
            + experimental_standard * experiment.tangential_sigma_N
        )
        experimental_normal = (
            experiment.normal_force_N
            + experimental_standard * np.copysign(experiment.normal_sigma_N, experiment.normal_force_N)
        )
        corrected_normal_boot = np.empty_like(normal_boot)
        gradients = np.empty(bootstrap_replicates)
        for index in range(bootstrap_replicates):
            replicate_gradient, replicate_normal_variance = fit_radial_gradient(
                normal_boot[index],
                charge_boot[index],
                experiment.radii_m,
                experimental_normal[index],
                experiment.normal_sigma_N**2,
                normal_variance,
                charge_variance,
                force_charge_covariance,
            )
            gradients[index] = replicate_gradient
            jt = 0.5 * np.mean(
                (tangential_boot[index] - experimental_tangential[index]) ** 2
                / tangential_denominator
            )
            corrected = (
                normal_boot[index]
                + charge_boot[index] * replicate_gradient * experiment.radii_m
            )
            corrected_normal_boot[index] = corrected
            jr = 0.5 * np.mean(
                (corrected - experimental_normal[index]) ** 2 / replicate_normal_variance
            )
            horizontal_objectives[index] = 0.5 * (jt + jr)

    for index in range(bootstrap_replicates):
        statistical_jz = (
            0.0
            if vertical_boot is None
            else 0.5 * np.mean(vertical_boot[index] ** 2 / vertical_variance)
        )
        if vertical_boot is not None:
            normalized = vertical_boot[index] / float(dust_weight_N)
            physical_vertical_objectives[index] = 0.5 * np.mean((normalized / 0.02) ** 2)
            vertical_rms_bootstrap[index] = np.sqrt(np.mean(normalized**2))
            vertical_maximum_bootstrap[index] = np.max(np.abs(normalized))
        selected_jz = (
            physical_vertical_objectives[index]
            if physical_vertical_objective
            else statistical_jz
        )
        objectives[index] = (2 * horizontal_objectives[index] + selected_jz) / (
            3.0 if vertical is not None else 1.0
        )
    objective = (
        (tangential_component + normal_component + vertical_component) / 3.0
        if vertical is not None
        else tangential_component + normal_component
    )
    objective_variance = max(float(np.var(objectives, ddof=1)), 1.0e-12)
    horizontal_component = 0.5 * (tangential_component + normal_component)
    horizontal_variance = max(
        float(np.var(horizontal_objectives, ddof=1)), 1.0e-12
    )
    vertical_physical_component = (
        0.0
        if vertical is None
        else 0.5 * float(np.mean((vertical_mean / (0.02 * float(dust_weight_N))) ** 2))
    )
    if horizontal_objective_only:
        objective, objective_variance = horizontal_component, horizontal_variance
    vertical_physical_variance = (
        1.0e-12
        if vertical is None
        else max(float(np.var(physical_vertical_objectives, ddof=1)), 1.0e-12)
    )
    vertical_rms_variance = (
        1.0e-12
        if vertical is None
        else max(float(np.var(vertical_rms_bootstrap, ddof=1)), 1.0e-12)
    )
    vertical_maximum_variance = (
        1.0e-12
        if vertical is None
        else max(float(np.var(vertical_maximum_bootstrap, ddof=1)), 1.0e-12)
    )
    corrected_sem = corrected_normal_boot.std(axis=0, ddof=1)
    rows = []
    for i, particle_id in enumerate(experiment.particle_ids):
        rows.append(
            {
                "particle_id": int(particle_id),
                "radius_m": float(experiment.radii_m[i]),
                "experimental_tangential_N": float(experiment.tangential_force_N[i]),
                "experimental_tangential_sigma_N": float(
                    experiment.tangential_sigma_N[i]
                ),
                "simulated_tangential_N": float(tangential_mean[i]),
                "simulated_tangential_sem_N": float(math.sqrt(tangential_variance[i])),
                "simulated_tangential_ci95_low_N": float(
                    tangential_mean[i] - 1.96 * math.sqrt(tangential_variance[i])
                ),
                "simulated_tangential_ci95_high_N": float(
                    tangential_mean[i] + 1.96 * math.sqrt(tangential_variance[i])
                ),
                "experimental_normal_N": float(experiment.normal_force_N[i]),
                "experimental_normal_sigma_N": float(experiment.normal_sigma_N[i]),
                "simulated_normal_N": float(normal_mean[i]),
                "simulated_normal_sem_N": float(math.sqrt(normal_variance[i])),
                "radial_field_force_N": float(
                    charge_mean[i] * gradient * experiment.radii_m[i]
                ),
                "corrected_normal_N": float(corrected_normal[i]),
                "corrected_normal_sem_N": float(corrected_sem[i]),
                "corrected_normal_ci95_low_N": float(
                    corrected_normal[i] - 1.96 * corrected_sem[i]
                ),
                "corrected_normal_ci95_high_N": float(
                    corrected_normal[i] + 1.96 * corrected_sem[i]
                ),
                "mean_charge_C": float(charge_mean[i]),
                "charge_sem_C": float(math.sqrt(charge_variance[i])),
                "charge_ci95_low_C": float(
                    charge_mean[i] - 1.96 * math.sqrt(charge_variance[i])
                ),
                "charge_ci95_high_C": float(
                    charge_mean[i] + 1.96 * math.sqrt(charge_variance[i])
                ),
                "mean_vertical_force_N": float(vertical_mean[i]),
                "vertical_force_sem_N": float(math.sqrt(vertical_variance[i])),
                "vertical_force_ci95_low_N": float(
                    vertical_mean[i] - 1.96 * math.sqrt(vertical_variance[i])
                ),
                "vertical_force_ci95_high_N": float(
                    vertical_mean[i] + 1.96 * math.sqrt(vertical_variance[i])
                ),
                "vertical_force_over_weight": float(
                    0.0 if dust_weight_N is None else vertical_mean[i] / dust_weight_N
                ),
            }
        )
    return ObjectiveResult(
        objective,
        objective_variance,
        tangential_component,
        normal_component,
        vertical_component,
        gradient,
        float(np.std(gradients, ddof=1)),
        block_length,
        bootstrap_replicates,
        vertical_rms,
        vertical_maximum,
        vertical_contains_zero,
        tuple(rows),
        horizontal_component,
        horizontal_variance,
        vertical_physical_component,
        vertical_physical_variance,
        vertical_rms_variance,
        vertical_maximum_variance,
        raw_horizontal_component,
    )


def matern52_kernel(
    left: np.ndarray, right: np.ndarray, amplitude: float, length_scales: np.ndarray
) -> np.ndarray:
    delta = (left[:, None, :] - right[None, :, :]) / length_scales
    distance = np.sqrt(np.sum(delta**2, axis=2))
    root5_distance = math.sqrt(5.0) * distance
    return (
        amplitude**2
        * (1.0 + root5_distance + 5.0 * distance**2 / 3.0)
        * np.exp(-root5_distance)
    )


class HeteroscedasticGP:
    """Small Matérn-5/2 GP with known, point-dependent observation noise."""

    def __init__(self) -> None:
        self.x: np.ndarray | None = None
        self.y_mean = 0.0
        self.y_scale = 1.0
        self.amplitude = 1.0
        self.length_scales = np.ones(2)
        self._cholesky: np.ndarray | None = None
        self._alpha: np.ndarray | None = None

    def fit(
        self, x: np.ndarray, y: np.ndarray, noise_variance: np.ndarray
    ) -> HeteroscedasticGP:
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        noise = np.asarray(noise_variance, dtype=np.float64)
        if (
            x.ndim != 2
            or x.shape[1] < 1
            or y.shape != (len(x),)
            or noise.shape != y.shape
        ):
            raise ValueError("GP inputs must be (n,d), (n,), and (n,)")
        if np.any(noise <= 0.0):
            raise ValueError("GP observation variances must be positive")
        self.x = x
        dimension = x.shape[1]
        self.y_mean = float(np.mean(y))
        self.y_scale = max(float(np.std(y)), abs(self.y_mean) * 0.05, 1.0e-9)
        normalized_y = (y - self.y_mean) / self.y_scale
        normalized_noise = noise / self.y_scale**2

        def factor(parameters: np.ndarray):
            amplitude = math.exp(float(parameters[0]))
            scales = np.exp(parameters[1:])
            covariance = matern52_kernel(x, x, amplitude, scales)
            covariance.flat[:: len(x) + 1] += normalized_noise + 1.0e-9
            chol = linalg.cholesky(covariance, lower=True, check_finite=False)
            alpha = linalg.cho_solve((chol, True), normalized_y, check_finite=False)
            return chol, alpha

        def likelihood(parameters: np.ndarray) -> float:
            try:
                chol, alpha = factor(parameters)
            except linalg.LinAlgError:
                return 1.0e100
            value = 0.5 * float(normalized_y @ alpha)
            value += float(np.sum(np.log(np.diag(chol))))
            value += 0.5 * len(x) * math.log(2.0 * math.pi)
            # Weak MAP regularization stabilizes the first few evaluations.
            value += 0.5 * float(np.sum((parameters[1:] - math.log(0.3)) ** 2 / 1.5**2))
            return value

        initial = np.log(np.asarray([1.0] + [0.3] * dimension))
        result = optimize.minimize(
            likelihood,
            initial,
            method="L-BFGS-B",
            bounds=((math.log(0.01), math.log(100.0)),)
            + ((math.log(0.03), math.log(3.0)),) * dimension,
        )
        parameters = (
            result.x if result.success and np.all(np.isfinite(result.x)) else initial
        )
        self.amplitude = math.exp(float(parameters[0]))
        self.length_scales = np.exp(parameters[1:])
        self._cholesky, self._alpha = factor(parameters)
        return self

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.x is None or self._cholesky is None or self._alpha is None:
            raise RuntimeError("fit the GP before prediction")
        query = np.asarray(x, dtype=np.float64)
        cross = matern52_kernel(self.x, query, self.amplitude, self.length_scales)
        mean = cross.T @ self._alpha
        solved = linalg.solve_triangular(
            self._cholesky, cross, lower=True, check_finite=False
        )
        variance = np.maximum(self.amplitude**2 - np.sum(solved**2, axis=0), 1.0e-12)
        return self.y_mean + self.y_scale * mean, self.y_scale**2 * variance


def normal_expected_improvement(
    mean: np.ndarray, variance: np.ndarray, incumbent: float
) -> np.ndarray:
    sigma = np.sqrt(np.maximum(variance, np.finfo(float).tiny))
    improvement = incumbent - mean
    z = improvement / sigma
    return improvement * special.ndtr(z) + sigma * np.exp(-0.5 * z**2) / math.sqrt(
        2.0 * math.pi
    )


def objective_variance_with_field_drift(
    bootstrap_variance: float,
    current_objective: float,
    previous_objective: float,
    *,
    field_converged: bool,
) -> float:
    """Add unresolved inner-iteration drift to an observation variance."""
    values = (bootstrap_variance, current_objective, previous_objective)
    if not all(math.isfinite(value) for value in values) or bootstrap_variance <= 0.0:
        raise ValueError("objective values and positive variance must be finite")
    drift = 0.0 if field_converged else current_objective - previous_objective
    return float(bootstrap_variance + drift**2)


def propose_noisy_expected_improvement(
    gp: HeteroscedasticGP,
    incumbent: float,
    *,
    seed: int,
    candidate_count: int = 4096,
    fantasies: int = 512,
) -> tuple[np.ndarray, float, float]:
    if candidate_count < 16 or fantasies < 8:
        raise ValueError("NEI candidate and fantasy counts are too small")
    if gp.x is None:
        raise RuntimeError("fit the GP before proposing a point")
    dimension = gp.x.shape[1]
    sampler = stats.qmc.Sobol(d=dimension, scramble=True, seed=seed)
    power = math.ceil(math.log2(candidate_count))
    candidates = sampler.random_base2(power)[:candidate_count]
    mean, variance = gp.predict(candidates)
    rng = np.random.default_rng(seed + 17)
    observed_mean, observed_variance = gp.predict(gp.x)
    incumbent_samples = np.min(
        observed_mean[:, None]
        + np.sqrt(observed_variance)[:, None]
        * rng.normal(size=(len(observed_mean), fantasies)),
        axis=0,
    )
    samples = mean[:, None] + np.sqrt(variance)[:, None] * rng.normal(
        size=(len(candidates), fantasies)
    )
    acquisition = np.mean(np.maximum(incumbent_samples[None, :] - samples, 0.0), axis=1)
    top = np.argsort(acquisition)[-16:]
    local_standard = rng.normal(size=fantasies)

    def negative_ei(point: np.ndarray) -> float:
        local_mean, local_variance = gp.predict(np.asarray(point)[None, :])
        local_samples = local_mean[0] + math.sqrt(local_variance[0]) * local_standard
        return -float(np.mean(np.maximum(incumbent_samples - local_samples, 0.0)))

    best_point = candidates[int(np.argmax(acquisition))]
    best_value = float(np.max(acquisition))
    for index in top:
        result = optimize.minimize(
            negative_ei,
            candidates[index],
            method="L-BFGS-B",
            bounds=((0.0, 1.0),) * dimension,
        )
        if result.success:
            value = -float(result.fun)
            if value > best_value:
                best_point = np.asarray(result.x)
                best_value = value
    selected_mean, selected_variance = gp.predict(best_point[None, :])
    selected_samples = selected_mean[0] + math.sqrt(selected_variance[0]) * rng.normal(
        size=fantasies
    )
    probability = float(np.mean(selected_samples < 0.99 * incumbent_samples))
    return best_point, best_value, probability


def propose_constrained_noisy_expected_improvement(
    objective_gp: HeteroscedasticGP,
    log_rms_gp: HeteroscedasticGP,
    log_maximum_gp: HeteroscedasticGP,
    incumbent: float | None,
    *,
    rms_limit: float,
    maximum_limit: float,
    seed: int,
    candidate_count: int = 4096,
    fantasies: int = 512,
) -> tuple[np.ndarray, float, float, float]:
    """Feasibility-weighted noisy EI for two probabilistic constraints."""
    if candidate_count < 16 or fantasies < 8:
        raise ValueError("constrained NEI candidate and fantasy counts are too small")
    if objective_gp.x is None:
        raise RuntimeError("fit all GPs before proposing a constrained point")
    dimension = objective_gp.x.shape[1]
    sampler = stats.qmc.Sobol(d=dimension, scramble=True, seed=seed)
    candidates = sampler.random_base2(math.ceil(math.log2(candidate_count)))[
        :candidate_count
    ]

    rng = np.random.default_rng(seed + 17)

    def acquisition_values(
        points: np.ndarray, standards: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        rms_mean, rms_variance = log_rms_gp.predict(points)
        max_mean, max_variance = log_maximum_gp.predict(points)
        p_rms = special.ndtr(
            (math.log(rms_limit) - rms_mean)
            / np.sqrt(np.maximum(rms_variance, np.finfo(float).tiny))
        )
        p_max = special.ndtr(
            (math.log(maximum_limit) - max_mean)
            / np.sqrt(np.maximum(max_variance, np.finfo(float).tiny))
        )
        feasibility = p_rms * p_max
        if incumbent is None:
            return feasibility, feasibility
        mean, variance = objective_gp.predict(points)
        if standards is None:
            ei = normal_expected_improvement(mean, variance, incumbent)
        else:
            samples = mean[:, None] + np.sqrt(variance)[:, None] * standards
            ei = np.mean(np.maximum(incumbent - samples, 0.0), axis=1)
        return ei * feasibility, feasibility

    acquisition, feasibility = acquisition_values(
        candidates, rng.normal(size=(len(candidates), fantasies))
    )
    top = np.argsort(acquisition)[-16:]
    local_standard = rng.normal(size=(1, fantasies))

    def negative_acquisition(point: np.ndarray) -> float:
        value, _ = acquisition_values(np.asarray(point)[None, :], local_standard)
        return -float(value[0])

    best_index = int(np.argmax(acquisition))
    best_point = candidates[best_index]
    best_value = float(acquisition[best_index])
    for index in top:
        result = optimize.minimize(
            negative_acquisition,
            candidates[index],
            method="L-BFGS-B",
            bounds=((0.0, 1.0),) * dimension,
        )
        if result.success and -float(result.fun) > best_value:
            best_point = np.asarray(result.x)
            best_value = -float(result.fun)
    _, selected_feasibility = acquisition_values(best_point[None, :])
    improvement_probability = float(selected_feasibility[0])
    if incumbent is not None:
        mean, variance = objective_gp.predict(best_point[None, :])
        improvement_probability *= float(
            special.ndtr((0.99 * incumbent - mean[0]) / math.sqrt(variance[0]))
        )
    return best_point, best_value, improvement_probability, float(selected_feasibility[0])


def scale_parameters(
    electron_temperature_eV: float,
    density_m3: float,
    temperature_bounds_eV: tuple[float, float],
    density_bounds_m3: tuple[float, float],
    electron_sticking_probability: float | None = None,
    electron_sticking_bounds: tuple[float, float] = (0.0, 1.0),
) -> np.ndarray:
    lower_t, upper_t = temperature_bounds_eV
    lower_n, upper_n = map(math.log10, density_bounds_m3)
    values = [
            (electron_temperature_eV - lower_t) / (upper_t - lower_t),
            (math.log10(density_m3) - lower_n) / (upper_n - lower_n),
    ]
    if electron_sticking_probability is not None:
        lower_s, upper_s = electron_sticking_bounds
        values.append(
            (electron_sticking_probability - lower_s) / (upper_s - lower_s)
        )
    return np.asarray(values)


def unscale_parameters(
    point: np.ndarray,
    temperature_bounds_eV: tuple[float, float],
    density_bounds_m3: tuple[float, float],
    electron_sticking_bounds: tuple[float, float] | None = None,
) -> tuple[float, ...]:
    point = np.clip(np.asarray(point, dtype=np.float64), 0.0, 1.0)
    lower_t, upper_t = temperature_bounds_eV
    lower_n, upper_n = map(math.log10, density_bounds_m3)
    values = [
        float(lower_t + point[0] * (upper_t - lower_t)),
        float(10.0 ** (lower_n + point[1] * (upper_n - lower_n))),
    ]
    if electron_sticking_bounds is not None:
        if len(point) != 3:
            raise ValueError("three-dimensional point required for sticking parameter")
        lower_s, upper_s = electron_sticking_bounds
        values.append(float(lower_s + point[2] * (upper_s - lower_s)))
    return tuple(values)


__all__ = [
    "ExperimentalForces",
    "HeteroscedasticGP",
    "ObjectiveResult",
    "choose_block_length",
    "evaluate_force_objective",
    "ExponentialFieldFit",
    "fit_required_field_exponential",
    "fit_radial_gradient",
    "load_experimental_forces",
    "moving_block_indices",
    "normal_expected_improvement",
    "objective_variance_with_field_drift",
    "project_xy_forces",
    "propose_noisy_expected_improvement",
    "propose_constrained_noisy_expected_improvement",
    "scale_parameters",
    "unscale_parameters",
]
