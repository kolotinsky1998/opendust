#!/usr/bin/env python3
"""Run the local constrained BO with a monotone exponential axial field."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from scipy import stats

from bayesian_optimization import (
    HeteroscedasticGP,
    propose_constrained_noisy_expected_improvement,
    scale_parameters,
    unscale_parameters,
)
from run_bayesian_optimization import (
    analyze_evaluation,
    log_event,
    optimization_fingerprint,
    write_evaluations_csv,
)
from simulation import (
    atomic_write_json,
    evaluation_case,
    load_config,
    run_evaluation,
    smoke_config,
)

HERE = Path(__file__).resolve().parent


def discover_local_evaluations(config):
    records = []
    root = config.output_dir / "evaluations"
    if root.is_dir():
        for path in root.glob("evaluation_*/objective.json"):
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if (
                value.get("status") == "complete"
                and int(value.get("evaluation_index", 10000)) < 10000
                and value.get("optimization_fingerprint")
                == optimization_fingerprint(config)
            ):
                records.append(value)
    records.sort(key=lambda value: int(value["evaluation_index"]))
    return records


def initial_design(config) -> list[tuple[float, float, float]]:
    points = list(config.initial_design)
    if len(points) > 8:
        raise ValueError("local initial design may contain at most eight anchors")
    if len(points) < 8:
        sobol = stats.qmc.Sobol(d=3, scramble=True, seed=config.base_seed + 4242)
        candidates = sobol.random_base2(3)
        for point in candidates:
            candidate = unscale_parameters(
                point,
                config.temperature_bounds_eV,
                config.density_bounds_m3,
                config.electron_sticking_bounds,
            )
            scaled = scale_parameters(
                candidate[0],
                candidate[1],
                config.temperature_bounds_eV,
                config.density_bounds_m3,
                candidate[2],
                electron_sticking_bounds=config.electron_sticking_bounds,
            )
            existing = [
                scale_parameters(
                    value[0],
                    value[1],
                    config.temperature_bounds_eV,
                    config.density_bounds_m3,
                    value[2],
                    electron_sticking_bounds=config.electron_sticking_bounds,
                )
                for value in points
            ]
            if not existing or min(np.linalg.norm(scaled - value) for value in existing) > 1e-4:
                points.append(tuple(map(float, candidate)))
            if len(points) == 8:
                break
    return points


def _training(config, records):
    x = np.asarray(
        [
            scale_parameters(
                row["electron_temperature_eV"],
                row["reference_density_m3"],
                config.temperature_bounds_eV,
                config.density_bounds_m3,
                row["electron_sticking_probability"],
                config.electron_sticking_bounds,
            )
            for row in records
        ]
    )
    horizontal = np.asarray([row["horizontal_component"] for row in records])
    horizontal_variance = np.asarray([row["horizontal_variance"] for row in records])
    rms = np.maximum(
        np.asarray([row["vertical_rms_over_weight"] for row in records]), 1e-12
    )
    maximum = np.maximum(
        np.asarray([row["vertical_max_abs_over_weight"] for row in records]), 1e-12
    )
    rms_log_variance = np.asarray([row["vertical_rms_variance"] for row in records]) / rms**2
    maximum_log_variance = np.asarray(
        [row["vertical_maximum_variance"] for row in records]
    ) / maximum**2
    return (
        x,
        horizontal,
        np.maximum(horizontal_variance, 1e-12),
        np.log(rms),
        np.maximum(rms_log_variance, 1e-12),
        np.log(maximum),
        np.maximum(maximum_log_variance, 1e-12),
    )


def propose(config, records):
    design = initial_design(config)
    if len(records) < len(design):
        return (*design[len(records)], None, None, None)
    x, y, yvar, log_rms, rms_var, log_max, max_var = _training(config, records)
    objective_gp = HeteroscedasticGP().fit(x, y, yvar)
    rms_gp = HeteroscedasticGP().fit(x, log_rms, rms_var)
    maximum_gp = HeteroscedasticGP().fit(x, log_max, max_var)
    feasible = [
        row
        for row in records
        if row.get("field_converged", False)
        and row.get("tail_safe", False)
        and row["vertical_rms_over_weight"] < config.vertical_rms_acceptance
        and row["vertical_max_abs_over_weight"] < config.vertical_max_acceptance
    ]
    incumbent = (
        None
        if not feasible
        else min(float(row["horizontal_component"]) for row in feasible)
    )
    for attempt in range(64):
        point, acquisition, improvement, feasibility = (
            propose_constrained_noisy_expected_improvement(
                objective_gp,
                rms_gp,
                maximum_gp,
                incumbent,
                rms_limit=config.vertical_rms_acceptance,
                maximum_limit=config.vertical_max_acceptance,
                seed=config.base_seed + 1877 * len(records) + attempt,
                candidate_count=config.acquisition_candidates,
                fantasies=config.acquisition_fantasies,
            )
        )
        if np.min(np.linalg.norm(x - point[None, :], axis=1)) > 1e-4:
            parameters = unscale_parameters(
                point,
                config.temperature_bounds_eV,
                config.density_bounds_m3,
                config.electron_sticking_bounds,
            )
            return (*parameters, acquisition, improvement, feasibility)
    raise RuntimeError("constrained acquisition repeatedly proposed duplicate points")


def violation(config, row) -> float:
    return (
        (float(row["vertical_rms_over_weight"]) / config.vertical_rms_acceptance) ** 2
        + (
            float(row["vertical_max_abs_over_weight"])
            / config.vertical_max_acceptance
        )
        ** 2
    )


def ranking_key(config, row):
    feasible = bool(
        row.get("field_converged", False)
        and row.get("tail_safe", False)
        and row["vertical_rms_over_weight"] < config.vertical_rms_acceptance
        and row["vertical_max_abs_over_weight"] < config.vertical_max_acceptance
    )
    return (
        0 if feasible else 1,
        float(row["horizontal_component"]) if feasible else violation(config, row),
        float(row["horizontal_component"]),
    )


def validate_two(config, records):
    selected = []
    for row in sorted(records, key=lambda item: ranking_key(config, item)):
        point = scale_parameters(
            row["electron_temperature_eV"],
            row["reference_density_m3"],
            config.temperature_bounds_eV,
            config.density_bounds_m3,
            row["electron_sticking_probability"],
            config.electron_sticking_bounds,
        )
        if not selected or all(
            np.linalg.norm(point - previous[1]) > 0.05 for previous in selected
        ):
            selected.append((row, point))
        if len(selected) == 2:
            break
    results = []
    for order, (source, _) in enumerate(selected):
        case = evaluation_case(
            config,
            10000 + order,
            float(source["electron_temperature_eV"]),
            float(source["reference_density_m3"]),
            float(source["electron_sticking_probability"]),
        )
        case = replace(
            case,
            name=f"validation_{order+1}_of_{source['case_name']}",
            seed=case.seed + config.validation_seed_offset * (order + 1),
        )
        started = time.monotonic()
        run_evaluation(config, case)
        result = analyze_evaluation(config, case, time.monotonic() - started)
        result["source_evaluation_index"] = int(source["evaluation_index"])
        result["confirmed"] = bool(
            result["field_converged"]
            and result.get("tail_safe", False)
            and result["vertical_rms_over_weight"] < config.vertical_rms_acceptance
            and result["vertical_max_abs_over_weight"] < config.vertical_max_acceptance
        )
        def pooled(name, variance_name):
            values = np.asarray([float(source[name]), float(result[name])])
            variances = np.maximum(
                np.asarray([float(source[variance_name]), float(result[variance_name])]),
                1e-12,
            )
            weights = 1.0 / variances
            return float(np.sum(weights * values) / np.sum(weights)), float(1.0 / np.sum(weights))

        pooled_horizontal, pooled_horizontal_variance = pooled(
            "horizontal_component", "horizontal_variance"
        )
        pooled_rms, pooled_rms_variance = pooled(
            "vertical_rms_over_weight", "vertical_rms_variance"
        )
        pooled_maximum, pooled_maximum_variance = pooled(
            "vertical_max_abs_over_weight", "vertical_maximum_variance"
        )
        result["pooled_with_source"] = {
            "horizontal_component": pooled_horizontal,
            "horizontal_variance": pooled_horizontal_variance,
            "vertical_rms_over_weight": pooled_rms,
            "vertical_rms_variance": pooled_rms_variance,
            "vertical_max_abs_over_weight": pooled_maximum,
            "vertical_maximum_variance": pooled_maximum_variance,
            "physically_acceptable": bool(
                pooled_rms < config.vertical_rms_acceptance
                and pooled_maximum < config.vertical_max_acceptance
                and source.get("field_converged", False)
                and result.get("field_converged", False)
                and source.get("tail_safe", False)
                and result.get("tail_safe", False)
            ),
        }
        results.append(result)
    ranked_validations = sorted(
        results,
        key=lambda item: (
            0 if item["pooled_with_source"]["physically_acceptable"] else 1,
            item["pooled_with_source"]["horizontal_component"]
            if item["pooled_with_source"]["physically_acceptable"]
            else (
                item["pooled_with_source"]["vertical_rms_over_weight"]
                / config.vertical_rms_acceptance
            )
            ** 2
            + (
                item["pooled_with_source"]["vertical_max_abs_over_weight"]
                / config.vertical_max_acceptance
            )
            ** 2,
        ),
    )
    payload = {
        "results": results,
        "selected_validation": None if not ranked_validations else ranked_validations[0],
    }
    atomic_write_json(config.output_dir / "validation_results.json", payload)
    return results


def run(config):
    if config.field_model != "exponential" or not config.vertical_mode:
        raise ValueError("local workflow requires vertical exponential mode")
    started = time.monotonic()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    state_path = config.output_dir / "optimizer_state.json"
    low_improvement = 0
    stop_reason = "maximum_evaluations"
    while True:
        records = discover_local_evaluations(config)
        write_evaluations_csv(config, records)
        if len(records) >= config.max_evaluations:
            break
        remaining = config.slurm_wall_time_s - (time.monotonic() - started)
        required = (
            config.initial_runtime_reserve_s
            if not records
            else 4.0 * max(float(row["evaluation_duration_s"]) for row in records)
        ) + config.shutdown_reserve_s
        if remaining < required:
            stop_reason = "wall_time_guard"
            break
        temperature, density, sticking, acquisition, improvement, feasibility = propose(
            config, records
        )
        if len(records) >= config.minimum_evaluations_before_stopping:
            low_improvement = (
                low_improvement + 1
                if improvement is not None
                and improvement < config.low_improvement_probability
                else 0
            )
            if low_improvement >= config.consecutive_low_improvement:
                stop_reason = "low_constrained_improvement_probability"
                break
        case = evaluation_case(config, len(records), temperature, density, sticking)
        atomic_write_json(
            state_path,
            {
                "status": "running",
                "optimization_fingerprint": optimization_fingerprint(config),
                "active_evaluation": asdict(case),
                "completed_evaluations": len(records),
            },
        )
        evaluation_started = time.monotonic()
        log_event(
            config,
            "local_evaluation_started",
            evaluation_index=case.index,
            electron_temperature_eV=temperature,
            reference_density_m3=density,
            electron_sticking_probability=sticking,
            acquisition=acquisition,
            feasibility_probability=feasibility,
        )
        run_evaluation(config, case)
        record = analyze_evaluation(
            config,
            case,
            time.monotonic() - evaluation_started,
            acquisition,
            improvement,
        )
        record["feasibility_probability"] = 1.0 if feasibility is None else feasibility
        atomic_write_json(
            config.output_dir / "evaluations" / case.name / "objective.json", record
        )
        log_event(
            config,
            "local_evaluation_completed",
            evaluation_index=case.index,
            horizontal_component=record["horizontal_component"],
            vertical_rms=record["vertical_rms_over_weight"],
            vertical_maximum=record["vertical_max_abs_over_weight"],
            field_converged=record["field_converged"],
            tail_safe=record["tail_safe"],
            tail_safety_margin_V_m=record["tail_safety_margin_V_m"],
            field_growth_below_tail_V_m=record.get(
                "field_growth_below_tail_V_m"
            ),
        )
    records = discover_local_evaluations(config)
    write_evaluations_csv(config, records)
    validations = validate_two(config, records) if records else []
    validation_payload = (
        json.loads((config.output_dir / "validation_results.json").read_text())
        if validations
        else {"selected_validation": None}
    )
    best = min(records, key=lambda row: ranking_key(config, row)) if records else None
    state = {
        "status": "complete",
        "optimization_fingerprint": optimization_fingerprint(config),
        "stop_reason": stop_reason,
        "completed_evaluations": len(records),
        "best_evaluation": best,
        "validations": validations,
        "selected_validation": validation_payload["selected_validation"],
        "elapsed_s": time.monotonic() - started,
    }
    atomic_write_json(state_path, state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=HERE / "local_exponential_optimization_config.json"
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.output_dir is not None:
        config = replace(config, output_dir=args.output_dir.resolve())
    if args.smoke:
        config = smoke_config(config)
    run(config)


if __name__ == "__main__":
    main()
