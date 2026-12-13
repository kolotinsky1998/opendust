#!/usr/bin/env python3
"""Run the resumable plasma-parameter Bayesian optimization."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from bayesian_optimization import (
    HeteroscedasticGP,
    evaluate_force_objective,
    load_experimental_forces,
    objective_variance_with_field_drift,
    propose_noisy_expected_improvement,
    scale_parameters,
    unscale_parameters,
)
from simulation import (
    artifact_prefix,
    atomic_write_json,
    build_geometry,
    config_payload,
    evaluation_case,
    evaluation_directory,
    final_stage_prefix,
    load_config,
    read_stage,
    run_evaluation,
    smoke_config,
)


def _json_default(value: Any):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def log_event(config, event: str, **values: Any) -> None:
    record = {"unix_time": time.time(), "event": event, **values}
    config.output_dir.mkdir(parents=True, exist_ok=True)
    with (config.output_dir / "optimization.log").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, default=_json_default, sort_keys=True) + "\n")
    detail = " ".join(f"{key}={value}" for key, value in values.items())
    print(f"[{event}] {detail}", flush=True)


def optimization_fingerprint(config) -> str:
    payload = config_payload(config)
    payload["output_dir"] = str(config.output_dir)
    payload["experimental_force_csv"] = str(config.experimental_force_csv)
    payload["experimental_force_sha256"] = hashlib.sha256(
        config.experimental_force_csv.read_bytes()
    ).hexdigest()
    encoded = json.dumps(payload, default=_json_default, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


def _atomic_write_csv(
    path: Path, fieldnames: list[str], rows: list[dict[str, Any]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _objective_for_stage(config, case, metadata, arrays):
    experiment = load_experimental_forces(
        config.experimental_force_csv, project_normal_xy=config.project_normal_xy
    )
    if not np.array_equal(arrays["particle_ids"], experiment.particle_ids):
        raise ValueError("simulation and experiment particle IDs do not match")
    burn_in = int(metadata["burn_in_step"])
    force_history = arrays["nonexternal_force_history_N"][burn_in:]
    charge_history = arrays["charge_history_C"][burn_in:]
    vertical_history = None
    dust_weight = None
    if config.vertical_mode:
        dust_weight = config.dust_mass_kg * config.gravity_m_s2
        vertical_history = (
            arrays["nonexternal_force_history_N"][burn_in:, :, 2]
            + arrays["external_force_history_N"][burn_in:, :, 2]
            + dust_weight
        )
    return evaluate_force_objective(
        force_history,
        charge_history,
        experiment,
        vertical_force_history_N=vertical_history,
        dust_weight_N=dust_weight,
        physical_vertical_objective=config.combined_physical_vertical_objective,
        horizontal_objective_only=config.horizontal_objective_only,
        normalized_profile_objective=config.normalized_profile_objective,
        bootstrap_replicates=config.bootstrap_replicates,
        seed=case.seed + 7919,
    )


def analyze_evaluation(
    config,
    case,
    runtime_s: float,
    noisy_expected_improvement: float | None = None,
    improvement_probability: float | None = None,
    *,
    artifact_root: Path | None = None,
) -> dict[str, Any]:
    # A staged import writes reports before publishing the final run directory.
    files_config = replace(config, output_dir=artifact_root) if artifact_root else config
    directory = evaluation_directory(files_config, case)
    objective_path = directory / "objective.json"
    final_prefix = final_stage_prefix(files_config, case)
    metadata, arrays = read_stage(final_prefix)
    if objective_path.is_file():
        cached = json.loads(objective_path.read_text(encoding="utf-8"))
        if (
            cached.get("status") == "complete"
            and cached.get("force_report_version") == 2
            and cached.get("final_stage_fingerprint") == metadata.get("fingerprint")
            and cached.get("optimization_fingerprint")
            == optimization_fingerprint(config)
        ):
            return cached
    result = _objective_for_stage(config, case, metadata, arrays)
    chain_mean_vertical_force = float(
        np.mean(np.asarray(arrays["mean_total_force_N"])[:, 2])
    )
    chain_rms_vertical_force = float(
        np.sqrt(np.mean(np.asarray(arrays["mean_total_force_N"])[:, 2] ** 2))
    )
    tail_applied_field = float(arrays["input_field_sim_V_m"][-1])
    tail_required_field = float(arrays["required_field_sim_V_m"][-1])
    tail_required_sigma = float(
        arrays["sem_total_force_N"][-1, 2]
        / max(abs(float(arrays["mean_charge_C"][-1])), np.finfo(float).tiny)
    )
    tail_minimum_field = float(
        tail_required_field
        + config.exponential_tail_minimum_sigma * tail_required_sigma
    )
    tail_safety_margin = tail_applied_field - tail_minimum_field
    force_rows = [dict(row) for row in result.force_rows]
    _atomic_write_csv(
        directory / "force_comparison.csv", list(force_rows[0]), force_rows
    )
    manifest_path = directory / "evaluation_manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {}
    )
    field_converged = bool(
        manifest.get("field_converged", not config.vertical_mode)
    )
    field_drift = 0.0
    component_drifts = {
        "tangential_component_drift": 0.0,
        "normal_component_drift": 0.0,
        "vertical_component_drift": 0.0,
    }
    final_iteration = int(manifest.get("final_iteration", config.inner_iterations))
    if config.vertical_mode and not field_converged and final_iteration > 1:
        previous_metadata, previous_arrays = read_stage(
            artifact_prefix(files_config, case, final_iteration - 1)
        )
        previous_result = _objective_for_stage(
            config, case, previous_metadata, previous_arrays
        )
        field_drift = float(result.value - previous_result.value)
        component_drifts = {
            "tangential_component_drift": float(
                result.tangential_component - previous_result.tangential_component
            ),
            "normal_component_drift": float(
                result.normal_component - previous_result.normal_component
            ),
            "vertical_component_drift": float(
                result.vertical_component - previous_result.vertical_component
            ),
        }
    selected_objective = (
        result.horizontal_component
        if config.horizontal_objective_only
        else result.value
    )
    selected_variance = (
        result.horizontal_variance
        if config.horizontal_objective_only
        else result.variance
    )
    if config.horizontal_objective_only:
        field_drift = 0.5 * (
            component_drifts["tangential_component_drift"]
            + component_drifts["normal_component_drift"]
        )
    effective_objective_variance = objective_variance_with_field_drift(
        selected_variance,
        selected_objective,
        selected_objective - field_drift,
        field_converged=field_converged,
    )
    value = {
        "status": "complete",
        "force_report_version": 2,
        "optimization_fingerprint": optimization_fingerprint(config),
        "evaluation_index": case.index,
        "case_name": case.name,
        "electron_temperature_eV": case.electron_temperature_eV,
        "reference_density_m3": case.reference_density_m3,
        "electron_sticking_probability": case.electron_sticking_probability,
        "objective": selected_objective,
        "search_objective": (
            result.horizontal_component
            if config.field_model == "exponential" or config.horizontal_objective_only
            else result.value
        ),
        "objective_variance": effective_objective_variance,
        "objective_std": math.sqrt(effective_objective_variance),
        "bootstrap_objective_variance": selected_variance,
        "field_nonconvergence_drift": field_drift,
        "field_nonconvergence_variance": field_drift**2,
        **component_drifts,
        "tangential_component": result.tangential_component,
        "normal_component": result.normal_component,
        "vertical_component": result.vertical_component,
        "horizontal_component": result.horizontal_component,
        "horizontal_variance": result.horizontal_variance,
        "horizontal_std": math.sqrt(result.horizontal_variance),
        "diagnostic_chain_mean_vertical_force_N": chain_mean_vertical_force,
        "diagnostic_chain_rms_vertical_force_N": chain_rms_vertical_force,
        "vertical_physical_component": result.vertical_physical_component,
        "vertical_physical_variance": result.vertical_physical_variance,
        "vertical_rms_over_weight": result.vertical_rms_over_weight,
        "vertical_rms_variance": result.vertical_rms_variance,
        "vertical_max_abs_over_weight": result.vertical_max_abs_over_weight,
        "vertical_maximum_variance": result.vertical_maximum_variance,
        "vertical_ci_contains_zero": result.vertical_ci_contains_zero,
        "radial_gradient_V_m2": result.radial_gradient_V_m2,
        "radial_gradient_std_V_m2": result.radial_gradient_std_V_m2,
        "block_length": result.block_length,
        "bootstrap_replicates": result.bootstrap_replicates,
        "evaluation_duration_s": runtime_s,
        "noisy_expected_improvement": (
            0.0 if noisy_expected_improvement is None else noisy_expected_improvement
        ),
        "probability_of_one_percent_improvement": (
            1.0 if improvement_probability is None else improvement_probability
        ),
        "final_stage_fingerprint": metadata["fingerprint"],
        "final_relative_field_change": metadata["relative_field_change"],
        "screening_length_m": metadata["screening_length_m"],
        "domain_radius_m": metadata["radius_m"],
        "domain_height_m": metadata["height_m"],
        "quadratic_z_min_m": metadata["quadratic_z_min_m"],
        "quadratic_z_max_m": metadata["quadratic_z_max_m"],
        "particle_count": metadata["particle_count"],
        "superion_weight": metadata["superion_weight"],
        "charge_sem_above_one_percent": metadata["charge_sem_above_one_percent"],
        "stationarity_warning": metadata["stationarity_warning"],
        "field_model": config.field_model,
        "tail_applied_field_V_m": tail_applied_field,
        "tail_required_field_V_m": tail_required_field,
        "tail_required_field_sigma_V_m": tail_required_sigma,
        "tail_minimum_field_V_m": tail_minimum_field,
        "tail_safety_margin_V_m": tail_safety_margin,
        "tail_safe": bool(
            config.field_model != "exponential" or tail_safety_margin >= 0.0
        ),
    }
    if config.normalized_profile_objective:
        value.update(
            objective_kind="normalized_profile_debiased",
            raw_horizontal_component=result.raw_horizontal_component,
            bootstrap_bias=result.raw_horizontal_component - result.horizontal_component,
        )
    field_metadata = metadata.get("field", {})
    if "E_infinity_V_m" in field_metadata:
        field_at_active_end = float(
            field_metadata["E_infinity_V_m"]
            - field_metadata["amplitude_V_m"]
            * math.exp(
                -(
                    metadata["quadratic_z_max_m"]
                    - field_metadata["z_reference_m"]
                )
                / field_metadata["length_m"]
            )
        )
        value.update(
            {
                "E_infinity_V_m": field_metadata["E_infinity_V_m"],
                "field_amplitude_V_m": field_metadata["amplitude_V_m"],
                "field_length_m": field_metadata["length_m"],
                "field_z_reference_m": field_metadata["z_reference_m"],
                "field_at_active_end_V_m": field_at_active_end,
                "field_growth_below_tail_V_m": (
                    field_at_active_end - tail_applied_field
                ),
            }
        )
    if manifest:
        value["final_inner_iteration"] = int(manifest["final_iteration"])
        value["field_converged"] = bool(manifest["field_converged"])
        value["confirmation_stage"] = bool(manifest.get("confirmation_stage", False))
    else:
        value["final_inner_iteration"] = config.inner_iterations
        value["field_converged"] = not config.vertical_mode
    value["physically_acceptable"] = bool(
        (not config.vertical_mode)
        or (
            result.vertical_rms_over_weight < config.vertical_rms_acceptance
            and result.vertical_max_abs_over_weight < config.vertical_max_acceptance
            and (
                config.field_model == "exponential"
                or result.vertical_ci_contains_zero
            )
            and (
                config.field_model != "exponential" or value["tail_safe"]
            )
            and value["field_converged"]
        )
    )
    atomic_write_json(objective_path, value)
    return value


def discover_evaluations(config) -> list[dict[str, Any]]:
    records = []
    root = config.output_dir / "evaluations"
    if root.is_dir():
        for path in root.glob("evaluation_*/objective.json"):
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if value.get("status") == "complete" and value.get(
                "optimization_fingerprint"
            ) == optimization_fingerprint(config):
                records.append(value)
    records.sort(key=lambda value: int(value["evaluation_index"]))
    return records


def write_evaluations_csv(config, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    columns = [
        "evaluation_index",
        "case_name",
        "electron_temperature_eV",
        "reference_density_m3",
        "electron_sticking_probability",
        "objective",
        "search_objective",
        "objective_variance",
        "objective_std",
        "bootstrap_objective_variance",
        "field_nonconvergence_drift",
        "field_nonconvergence_variance",
        "tangential_component_drift",
        "normal_component_drift",
        "vertical_component_drift",
        "tangential_component",
        "normal_component",
        "vertical_component",
        "horizontal_component",
        "horizontal_variance",
        "horizontal_std",
        "diagnostic_chain_mean_vertical_force_N",
        "diagnostic_chain_rms_vertical_force_N",
        "vertical_physical_component",
        "vertical_physical_variance",
        "vertical_rms_over_weight",
        "vertical_rms_variance",
        "vertical_max_abs_over_weight",
        "vertical_maximum_variance",
        "vertical_ci_contains_zero",
        "radial_gradient_V_m2",
        "radial_gradient_std_V_m2",
        "block_length",
        "bootstrap_replicates",
        "evaluation_duration_s",
        "noisy_expected_improvement",
        "probability_of_one_percent_improvement",
        "final_relative_field_change",
        "final_inner_iteration",
        "field_converged",
        "confirmation_stage",
        "physically_acceptable",
        "screening_length_m",
        "domain_radius_m",
        "domain_height_m",
        "quadratic_z_min_m",
        "quadratic_z_max_m",
        "particle_count",
        "superion_weight",
        "charge_sem_above_one_percent",
        "stationarity_warning",
        "field_model",
        "E_infinity_V_m",
        "field_amplitude_V_m",
        "field_length_m",
        "field_z_reference_m",
        "tail_applied_field_V_m",
        "tail_required_field_V_m",
        "tail_required_field_sigma_V_m",
        "tail_minimum_field_V_m",
        "tail_safety_margin_V_m",
        "tail_safe",
        "field_at_active_end_V_m",
        "field_growth_below_tail_V_m",
        "feasibility_probability",
    ]
    if config.normalized_profile_objective:
        columns.extend(["objective_kind", "raw_horizontal_component", "bootstrap_bias"])
    _atomic_write_csv(
        config.output_dir / "evaluations.csv",
        columns,
        [{name: record.get(name, "") for name in columns} for record in records],
    )


def _training_data(config, records):
    points = np.asarray(
        [
            scale_parameters(
                record["electron_temperature_eV"],
                record["reference_density_m3"],
                config.temperature_bounds_eV,
                config.density_bounds_m3,
                (
                    record["electron_sticking_probability"]
                    if config.vertical_mode
                    else None
                ),
                config.electron_sticking_bounds,
            )
            for record in records
        ]
    )
    values = np.asarray([record["objective"] for record in records])
    variances = np.asarray([record["objective_variance"] for record in records])
    return points, values, variances


def propose_parameters(config, records):
    if not records:
        return (
            config.initial_temperature_eV,
            config.initial_density_m3,
            config.initial_electron_sticking_probability,
            None,
            None,
        )
    points, values, variances = _training_data(config, records)
    gp = HeteroscedasticGP().fit(points, values, variances)
    incumbent = float(np.min(values))
    for attempt in range(64):
        point, acquisition, probability = propose_noisy_expected_improvement(
            gp,
            incumbent,
            seed=config.base_seed + 1543 * len(records) + attempt,
            candidate_count=config.acquisition_candidates,
            fantasies=config.acquisition_fantasies,
        )
        if np.min(np.linalg.norm(points - point[None, :], axis=1)) > 1.0e-4:
            parameters = unscale_parameters(
                point,
                config.temperature_bounds_eV,
                config.density_bounds_m3,
                config.electron_sticking_bounds if config.vertical_mode else None,
            )
            temperature, density = parameters[:2]
            sticking = parameters[2] if config.vertical_mode else 1.0
            return temperature, density, sticking, acquisition, probability
    # Degenerate acquisition: deterministic maximin Sobol fallback.
    candidates = stats.qmc.Sobol(
        d=3 if config.vertical_mode else 2,
        scramble=True,
        seed=config.base_seed + len(records),
    ).random_base2(12)
    distances = np.min(
        np.linalg.norm(candidates[:, None, :] - points[None, :, :], axis=2), axis=1
    )
    point = candidates[int(np.argmax(distances))]
    parameters = unscale_parameters(
        point,
        config.temperature_bounds_eV,
        config.density_bounds_m3,
        config.electron_sticking_bounds if config.vertical_mode else None,
    )
    temperature, density = parameters[:2]
    sticking = parameters[2] if config.vertical_mode else 1.0
    return temperature, density, sticking, 0.0, 1.0


def _remaining_time_allows(
    config, started: float, records
) -> tuple[bool, float, float]:
    remaining = config.slurm_wall_time_s - (time.monotonic() - started)
    if records:
        maximum_runtime = max(
            float(record["evaluation_duration_s"]) for record in records
        )
        multiplier = config.runtime_multiplier + (1.0 if config.vertical_mode else 0.0)
        required = multiplier * maximum_runtime + config.shutdown_reserve_s
    else:
        required = config.initial_runtime_reserve_s + config.shutdown_reserve_s
    return remaining >= required, remaining, required


def run(config) -> dict[str, Any]:
    started = time.monotonic()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    experiment = load_experimental_forces(
        config.experimental_force_csv, project_normal_xy=config.project_normal_xy
    )
    state_path = config.output_dir / "optimizer_state.json"
    previous_state = {}
    if state_path.is_file():
        try:
            previous_state = json.loads(state_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            previous_state = {}
    fingerprint = optimization_fingerprint(config)
    low_improvement_count = (
        int(previous_state.get("consecutive_low_improvement", 0))
        if previous_state.get("optimization_fingerprint") == fingerprint
        else 0
    )
    stop_reason = "maximum_evaluations"
    log_event(
        config,
        "optimizer_started",
        max_evaluations=config.max_evaluations,
        inner_iterations=config.inner_iterations,
        particle_count=config.particle_count,
        experimental_particles=len(experiment.particle_ids),
    )
    while True:
        records = discover_evaluations(config)
        write_evaluations_csv(config, records)
        if len(records) >= config.max_evaluations:
            stop_reason = "maximum_evaluations"
            break
        allowed, remaining, required = _remaining_time_allows(config, started, records)
        if not allowed:
            stop_reason = "wall_time_guard"
            log_event(
                config, "wall_time_guard", remaining_s=remaining, required_s=required
            )
            break
        (
            temperature,
            density,
            sticking,
            acquisition,
            improvement_probability,
        ) = propose_parameters(config, records)
        if len(records) >= config.minimum_evaluations_before_stopping:
            if (
                improvement_probability is not None
                and improvement_probability < config.low_improvement_probability
            ):
                low_improvement_count += 1
            else:
                low_improvement_count = 0
            if low_improvement_count >= config.consecutive_low_improvement:
                stop_reason = "low_probability_of_one_percent_improvement"
                break
        case = evaluation_case(config, len(records), temperature, density, sticking)
        case_started = time.monotonic()
        log_event(
            config,
            "evaluation_started",
            evaluation_index=case.index,
            electron_temperature_eV=temperature,
            reference_density_m3=density,
            electron_sticking_probability=sticking,
            noisy_expected_improvement=acquisition,
            probability_of_one_percent_improvement=improvement_probability,
        )
        state = {
            "status": "running",
            "optimization_fingerprint": fingerprint,
            "completed_evaluations": len(records),
            "active_evaluation": asdict(case),
            "consecutive_low_improvement": low_improvement_count,
            "last_acquisition": acquisition,
            "last_improvement_probability": improvement_probability,
        }
        atomic_write_json(state_path, state)
        try:
            run_evaluation(config, case)
            record = analyze_evaluation(
                config,
                case,
                time.monotonic() - case_started,
                acquisition,
                improvement_probability,
            )
        except Exception as error:
            atomic_write_json(
                state_path,
                {
                    "status": "failed",
                    "optimization_fingerprint": fingerprint,
                    "completed_evaluations": len(records),
                    "active_evaluation": asdict(case),
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "elapsed_s": time.monotonic() - case_started,
                    "consecutive_low_improvement": low_improvement_count,
                },
            )
            log_event(
                config,
                "evaluation_failed",
                evaluation_index=case.index,
                duration_s=time.monotonic() - case_started,
                error_type=type(error).__name__,
                error=str(error),
            )
            raise
        log_event(
            config,
            "evaluation_completed",
            evaluation_index=case.index,
            duration_s=record["evaluation_duration_s"],
            objective=record["objective"],
            objective_std=record["objective_std"],
            tangential_component=record["tangential_component"],
            normal_component=record["normal_component"],
            vertical_component=record["vertical_component"],
            vertical_rms_over_weight=record["vertical_rms_over_weight"],
            vertical_max_abs_over_weight=record["vertical_max_abs_over_weight"],
            physically_acceptable=record["physically_acceptable"],
            radial_gradient_V_m2=record["radial_gradient_V_m2"],
        )
        atomic_write_json(
            state_path,
            {
                "status": "between_evaluations",
                "optimization_fingerprint": fingerprint,
                "completed_evaluations": len(records) + 1,
                "consecutive_low_improvement": low_improvement_count,
                "last_completed_evaluation": case.index,
            },
        )

    records = discover_evaluations(config)
    write_evaluations_csv(config, records)
    objective_best = min(records, key=lambda record: record["objective"]) if records else None
    acceptable_records = [
        record for record in records if record.get("physically_acceptable", True)
    ]
    best = (
        min(acceptable_records, key=lambda record: record["objective"])
        if acceptable_records
        else objective_best
    )
    validation = None
    if config.vertical_mode and records:
        acceptable = [record for record in records if record["physically_acceptable"]]
        validation_target = (
            min(acceptable, key=lambda record: record["objective"])
            if acceptable
            else None
        )
        if validation_target is not None:
            validation_case = evaluation_case(
                config,
                10000 + int(validation_target["evaluation_index"]),
                float(validation_target["electron_temperature_eV"]),
                float(validation_target["reference_density_m3"]),
                float(validation_target["electron_sticking_probability"]),
            )
            validation_case = replace(
                validation_case,
                name=f"validation_of_{validation_target['case_name']}",
                seed=validation_case.seed + config.validation_seed_offset,
            )
            validation_started = time.monotonic()
            log_event(
                config,
                "validation_started",
                source_evaluation=validation_target["evaluation_index"],
                case_name=validation_case.name,
            )
            run_evaluation(config, validation_case)
            validation = analyze_evaluation(
                config, validation_case, time.monotonic() - validation_started
            )
            validation["source_evaluation_index"] = validation_target[
                "evaluation_index"
            ]
            validation["confirmed"] = bool(validation["physically_acceptable"])
            atomic_write_json(config.output_dir / "validation_result.json", validation)
            log_event(
                config,
                "validation_completed",
                confirmed=validation["confirmed"],
                objective=validation["objective"],
                vertical_rms_over_weight=validation["vertical_rms_over_weight"],
            )
    final_state = {
        "status": "complete",
        "optimization_fingerprint": fingerprint,
        "stop_reason": stop_reason,
        "completed_evaluations": len(records),
        "consecutive_low_improvement": low_improvement_count,
        "elapsed_s": time.monotonic() - started,
        "best_evaluation": best,
        "best_objective_evaluation": objective_best,
        "has_physically_acceptable_evaluation": bool(acceptable_records),
        "validation": validation,
    }
    atomic_write_json(state_path, final_state)
    log_event(
        config,
        "optimizer_stopped",
        stop_reason=stop_reason,
        completed_evaluations=len(records),
        best_objective=None if best is None else best["objective"],
    )
    return final_state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=HERE / "optimization_config.json"
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--describe-initial-geometry", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.output_dir is not None:
        from dataclasses import replace

        config = replace(config, output_dir=args.output_dir.resolve())
    if args.smoke:
        config = smoke_config(config)
    if args.describe_initial_geometry:
        case = evaluation_case(
            config, 0, config.initial_temperature_eV, config.initial_density_m3
        )
        geometry = build_geometry(config, case)
        print(json.dumps(asdict(geometry), indent=2, default=_json_default))
        return
    run(config)


if __name__ == "__main__":
    main()
