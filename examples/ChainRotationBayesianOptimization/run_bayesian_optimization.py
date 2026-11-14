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
from dataclasses import asdict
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
    propose_noisy_expected_improvement,
    scale_parameters,
    unscale_parameters,
)
from simulation import (
    artifact_prefix,
    atomic_write_json,
    build_geometry,
    evaluation_case,
    evaluation_directory,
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
    payload = asdict(config)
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


def analyze_evaluation(
    config,
    case,
    runtime_s: float,
    noisy_expected_improvement: float | None = None,
    improvement_probability: float | None = None,
) -> dict[str, Any]:
    directory = evaluation_directory(config, case)
    objective_path = directory / "objective.json"
    final_prefix = artifact_prefix(config, case, config.inner_iterations)
    metadata, arrays = read_stage(final_prefix)
    if objective_path.is_file():
        cached = json.loads(objective_path.read_text(encoding="utf-8"))
        if (
            cached.get("status") == "complete"
            and cached.get("final_stage_fingerprint") == metadata.get("fingerprint")
            and cached.get("optimization_fingerprint")
            == optimization_fingerprint(config)
        ):
            return cached
    experiment = load_experimental_forces(config.experimental_force_csv)
    if not np.array_equal(arrays["particle_ids"], experiment.particle_ids):
        raise ValueError("simulation and experiment particle IDs do not match")
    burn_in = int(metadata["burn_in_step"])
    force_history = arrays["nonexternal_force_history_N"][burn_in:]
    charge_history = arrays["charge_history_C"][burn_in:]
    result = evaluate_force_objective(
        force_history,
        charge_history,
        experiment,
        bootstrap_replicates=config.bootstrap_replicates,
        seed=case.seed + 7919,
    )
    force_rows = [dict(row) for row in result.force_rows]
    _atomic_write_csv(
        directory / "force_comparison.csv", list(force_rows[0]), force_rows
    )
    value = {
        "status": "complete",
        "optimization_fingerprint": optimization_fingerprint(config),
        "evaluation_index": case.index,
        "case_name": case.name,
        "electron_temperature_eV": case.electron_temperature_eV,
        "reference_density_m3": case.reference_density_m3,
        "objective": result.value,
        "objective_variance": result.variance,
        "objective_std": math.sqrt(result.variance),
        "tangential_component": result.tangential_component,
        "normal_component": result.normal_component,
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
    }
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
        "objective",
        "objective_variance",
        "objective_std",
        "tangential_component",
        "normal_component",
        "radial_gradient_V_m2",
        "radial_gradient_std_V_m2",
        "block_length",
        "bootstrap_replicates",
        "evaluation_duration_s",
        "noisy_expected_improvement",
        "probability_of_one_percent_improvement",
        "final_relative_field_change",
        "screening_length_m",
        "domain_radius_m",
        "domain_height_m",
        "quadratic_z_min_m",
        "quadratic_z_max_m",
        "particle_count",
        "superion_weight",
        "charge_sem_above_one_percent",
        "stationarity_warning",
    ]
    _atomic_write_csv(
        config.output_dir / "evaluations.csv",
        columns,
        [{name: record[name] for name in columns} for record in records],
    )


def _training_data(config, records):
    points = np.asarray(
        [
            scale_parameters(
                record["electron_temperature_eV"],
                record["reference_density_m3"],
                config.temperature_bounds_eV,
                config.density_bounds_m3,
            )
            for record in records
        ]
    )
    values = np.asarray([record["objective"] for record in records])
    variances = np.asarray([record["objective_variance"] for record in records])
    return points, values, variances


def propose_parameters(config, records):
    if not records:
        return config.initial_temperature_eV, config.initial_density_m3, None, None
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
            temperature, density = unscale_parameters(
                point, config.temperature_bounds_eV, config.density_bounds_m3
            )
            return temperature, density, acquisition, probability
    # Degenerate acquisition: deterministic maximin Sobol fallback.
    candidates = stats.qmc.Sobol(
        d=2, scramble=True, seed=config.base_seed + len(records)
    ).random_base2(12)
    distances = np.min(
        np.linalg.norm(candidates[:, None, :] - points[None, :, :], axis=2), axis=1
    )
    point = candidates[int(np.argmax(distances))]
    temperature, density = unscale_parameters(
        point, config.temperature_bounds_eV, config.density_bounds_m3
    )
    return temperature, density, 0.0, 1.0


def _remaining_time_allows(
    config, started: float, records
) -> tuple[bool, float, float]:
    remaining = config.slurm_wall_time_s - (time.monotonic() - started)
    if records:
        maximum_runtime = max(
            float(record["evaluation_duration_s"]) for record in records
        )
        required = (
            config.runtime_multiplier * maximum_runtime + config.shutdown_reserve_s
        )
    else:
        required = config.initial_runtime_reserve_s + config.shutdown_reserve_s
    return remaining >= required, remaining, required


def run(config) -> dict[str, Any]:
    started = time.monotonic()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    experiment = load_experimental_forces(config.experimental_force_csv)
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
        temperature, density, acquisition, improvement_probability = propose_parameters(
            config, records
        )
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
        case = evaluation_case(config, len(records), temperature, density)
        case_started = time.monotonic()
        log_event(
            config,
            "evaluation_started",
            evaluation_index=case.index,
            electron_temperature_eV=temperature,
            reference_density_m3=density,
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
    best = min(records, key=lambda record: record["objective"]) if records else None
    final_state = {
        "status": "complete",
        "optimization_fingerprint": fingerprint,
        "stop_reason": stop_reason,
        "completed_evaluations": len(records),
        "consecutive_low_improvement": low_improvement_count,
        "elapsed_s": time.monotonic() - started,
        "best_evaluation": best,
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
