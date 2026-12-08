#!/usr/bin/env python3
"""Run synchronous three-GPU Bayesian optimization for updated forces."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def log_event(output_dir: Path, event: str, **values: Any) -> None:
    record = {"unix_time": time.time(), "event": event, **values}
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "optimization.log").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True, default=_json_default) + "\n")
    print(json.dumps(record, sort_keys=True, default=_json_default), flush=True)


def _json_default(value: Any):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _raw_config(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    base = path.resolve().parent
    for name in ("output_dir", "experimental_force_csv"):
        item = Path(value[name]).expanduser()
        value[name] = str(item.resolve() if item.is_absolute() else (base / item).resolve())
    return value


def sobol_initial_design(raw: dict[str, Any]) -> list[tuple[float, float, float]]:
    count = int(raw["sobol_initial_points"])
    sampler = stats.qmc.Sobol(d=3, scramble=True, seed=int(raw["base_seed"]))
    scaled = sampler.random_base2(math.ceil(math.log2(count)))[:count]
    t0, t1 = map(float, raw["temperature_bounds_eV"])
    n0, n1 = map(math.log10, raw["density_bounds_m3"])
    s0, s1 = map(float, raw["electron_sticking_bounds"])
    return [
        (
            t0 + point[0] * (t1 - t0),
            10.0 ** (n0 + point[1] * (n1 - n0)),
            s0 + point[2] * (s1 - s0),
        )
        for point in scaled
    ]


def _scaled_point(raw: dict[str, Any], record: dict[str, Any]) -> np.ndarray:
    from bayesian_optimization import scale_parameters

    return scale_parameters(
        float(record["electron_temperature_eV"]),
        float(record["reference_density_m3"]),
        tuple(raw["temperature_bounds_eV"]),
        tuple(raw["density_bounds_m3"]),
        float(record["electron_sticking_probability"]),
        tuple(raw["electron_sticking_bounds"]),
    )


def propose_gp_batch(
    raw: dict[str, Any], records: list[dict[str, Any]], batch_number: int
) -> list[tuple[float, float, float, float]]:
    """Greedy noisy-EI batch with posterior fantasies and duplicate rejection."""
    from bayesian_optimization import (
        HeteroscedasticGP,
        propose_noisy_expected_improvement,
        unscale_parameters,
    )

    points = np.asarray([_scaled_point(raw, record) for record in records])
    values = np.asarray([float(record["objective"]) for record in records])
    variances = np.asarray([float(record["objective_variance"]) for record in records])
    chosen: list[tuple[float, float, float, float]] = []
    rng = np.random.default_rng(int(raw["base_seed"]) + 100003 * batch_number)
    for slot in range(int(raw["batch_size"])):
        gp = HeteroscedasticGP().fit(points, values, variances)
        incumbent = float(np.min(values))
        selected = None
        selected_acquisition = 0.0
        for attempt in range(96):
            point, acquisition, _ = propose_noisy_expected_improvement(
                gp,
                incumbent,
                seed=int(raw["base_seed"]) + 7919 * batch_number + 101 * slot + attempt,
                candidate_count=int(raw["acquisition_candidates"]),
                fantasies=int(raw["acquisition_fantasies"]),
            )
            distance = float(np.min(np.linalg.norm(points - point[None, :], axis=1)))
            if distance > 1.0e-3:
                selected = point
                selected_acquisition = float(acquisition)
                break
        if selected is None:
            sampler = stats.qmc.Sobol(
                d=3,
                scramble=True,
                seed=int(raw["base_seed"]) + 3571 * batch_number + slot,
            )
            candidates = sampler.random_base2(12)
            distances = np.min(
                np.linalg.norm(candidates[:, None, :] - points[None, :, :], axis=2),
                axis=1,
            )
            selected = candidates[int(np.argmax(distances))]
        temperature, density, sticking = unscale_parameters(
            selected,
            tuple(raw["temperature_bounds_eV"]),
            tuple(raw["density_bounds_m3"]),
            tuple(raw["electron_sticking_bounds"]),
        )
        chosen.append((temperature, density, sticking, selected_acquisition))
        mean, variance = gp.predict(selected[None, :])
        fantasy = float(mean[0] + math.sqrt(float(variance[0])) * rng.normal())
        points = np.vstack((points, selected))
        values = np.append(values, fantasy)
        variances = np.append(variances, max(float(variance[0]), 1.0e-12))
    return chosen


def _worker_command(
    args: argparse.Namespace,
    point: dict[str, Any],
    result_path: Path,
    validation_output: Path | None = None,
) -> list[str]:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--config",
        str(args.config.resolve()),
        "--evaluation-index",
        str(point["evaluation_index"]),
        "--temperature-eV",
        str(point["electron_temperature_eV"]),
        "--density-m3",
        str(point["reference_density_m3"]),
        "--sticking",
        str(point["electron_sticking_probability"]),
        "--result-json",
        str(result_path),
    ]
    if args.smoke:
        command.append("--smoke")
    if validation_output is not None:
        command.extend(("--validation-output-dir", str(validation_output)))
    return command


def _launch_batch(
    args: argparse.Namespace,
    raw: dict[str, Any],
    output_dir: Path,
    batch: dict[str, Any],
    *,
    validation_output: Path | None = None,
) -> dict[str, Any]:
    processes: list[tuple[dict[str, Any], subprocess.Popen, Any, Path]] = []
    logs = output_dir / "worker_logs"
    logs.mkdir(parents=True, exist_ok=True)
    for slot, point in enumerate(batch["points"]):
        result_path = Path(point["result_json"])
        if result_path.is_file():
            point["status"] = "complete"
            continue
        log_path = logs / f"batch_{batch['batch_index']:03d}_gpu_{slot}.log"
        stream = log_path.open("a", encoding="utf-8")
        env = os.environ.copy()
        env.pop("JAX_PLATFORMS", None)
        env["CUDA_VISIBLE_DEVICES"] = str(slot)
        process = subprocess.Popen(
            _worker_command(args, point, result_path, validation_output),
            cwd=HERE,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            text=True,
        )
        point.update(status="running", gpu_slot=slot, pid=process.pid, log=str(log_path))
        processes.append((point, process, stream, result_path))
    for point, process, stream, result_path in processes:
        returncode = process.wait()
        stream.close()
        point["returncode"] = returncode
        point["status"] = "complete" if returncode == 0 and result_path.is_file() else "failed"
    batch["status"] = "complete"
    batch["finished_unix_time"] = time.time()
    batch["duration_s"] = batch["finished_unix_time"] - batch["started_unix_time"]
    return batch


def _write_batches_csv(output_dir: Path, batches: list[dict[str, Any]]) -> None:
    rows = []
    for batch in batches:
        for point in batch["points"]:
            rows.append(
                {
                    "batch_index": batch["batch_index"],
                    "phase": batch["phase"],
                    "evaluation_index": point["evaluation_index"],
                    "gpu_slot": point.get("gpu_slot", ""),
                    "status": point.get("status", ""),
                    "electron_temperature_eV": point["electron_temperature_eV"],
                    "reference_density_m3": point["reference_density_m3"],
                    "electron_sticking_probability": point["electron_sticking_probability"],
                    "acquisition": point.get("acquisition", ""),
                    "batch_duration_s": batch.get("duration_s", ""),
                }
            )
    path = output_dir / "batches.csv"
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["batch_index"])
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _worker(args: argparse.Namespace) -> None:
    from run_bayesian_optimization import analyze_evaluation
    from simulation import evaluation_case, load_config, run_evaluation, smoke_config

    config = load_config(args.config)
    if args.smoke:
        config = smoke_config(config)
    if args.validation_output_dir is not None:
        config = replace(config, output_dir=args.validation_output_dir.resolve())
    case = evaluation_case(
        config,
        args.evaluation_index,
        args.temperature_eV,
        args.density_m3,
        args.sticking,
    )
    if args.validation_output_dir is not None:
        case = replace(
            case,
            name=f"validation_{case.name}",
            seed=case.seed + config.validation_seed_offset,
        )
    started = time.monotonic()
    run_evaluation(config, case)
    result = analyze_evaluation(config, case, time.monotonic() - started)
    atomic_json(args.result_json, result)


def _records(config) -> list[dict[str, Any]]:
    from run_bayesian_optimization import discover_evaluations, write_evaluations_csv

    values = discover_evaluations(config)
    write_evaluations_csv(config, values)
    return values


def run_coordinator(args: argparse.Namespace) -> dict[str, Any]:
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from run_bayesian_optimization import optimization_fingerprint
    from simulation import load_config, smoke_config

    config = load_config(args.config)
    if args.smoke:
        config = smoke_config(config)
    raw = _raw_config(args.config)
    raw.update(
        output_dir=str(config.output_dir),
        max_evaluations=config.max_evaluations,
        sobol_initial_points=config.sobol_initial_points,
        gp_evaluations=config.gp_evaluations,
        batch_size=config.batch_size,
        final_validation_count=config.final_validation_count,
        acquisition_candidates=config.acquisition_candidates,
        acquisition_fantasies=config.acquisition_fantasies,
    )
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = optimization_fingerprint(config)
    log_event(
        output_dir,
        "batch_optimizer_started",
        batch_size=config.batch_size,
        maximum_evaluations=config.max_evaluations,
        sobol_initial_points=config.sobol_initial_points,
        gp_evaluations=config.gp_evaluations,
    )
    state_path = output_dir / "batch_optimizer_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
    previous_fingerprint = state.get("optimization_fingerprint")
    if previous_fingerprint not in {None, fingerprint}:
        raise RuntimeError(
            "existing batch optimizer state has a different fingerprint; "
            "use a new output directory or restore the matching configuration"
        )
    design_path = output_dir / "sobol_design.json"
    if design_path.is_file():
        design_payload = json.loads(design_path.read_text(encoding="utf-8"))
        if design_payload.get("optimization_fingerprint") != fingerprint:
            raise RuntimeError("Sobol design fingerprint does not match configuration")
        design = [tuple(row) for row in design_payload["points"]]
    else:
        design = sobol_initial_design(raw)
        atomic_json(
            design_path,
            {"optimization_fingerprint": fingerprint, "points": design},
        )
    batches = list(state.get("batches", []))
    started = time.monotonic()
    total_batches = config.max_evaluations // config.batch_size
    stop_reason = "maximum_evaluations"
    for batch_index in range(total_batches):
        existing = next((item for item in batches if item["batch_index"] == batch_index), None)
        if existing is not None and existing.get("status") == "complete":
            continue
        records = _records(config)
        completed_durations = [float(item["duration_s"]) for item in batches if item.get("duration_s")]
        remaining = config.slurm_wall_time_s - (time.monotonic() - started)
        if completed_durations:
            batch_runtime = max(completed_durations)
            required = (config.runtime_multiplier + 1.0) * batch_runtime + config.shutdown_reserve_s
        else:
            required = config.initial_runtime_reserve_s + config.shutdown_reserve_s
        if remaining < required:
            stop_reason = "wall_time_guard"
            state.update(
                status="wall_time_guard",
                optimization_fingerprint=fingerprint,
                batches=batches,
                remaining_s=remaining,
                required_s=required,
            )
            atomic_json(state_path, state)
            log_event(
                output_dir,
                "wall_time_guard",
                remaining_s=remaining,
                required_s=required,
            )
            break
        if existing is None:
            first_index = batch_index * config.batch_size
            if first_index < config.sobol_initial_points:
                proposals = [(*design[first_index + slot], 0.0) for slot in range(config.batch_size)]
                phase = "sobol"
            else:
                proposals = propose_gp_batch(raw, records, batch_index)
                phase = "gp"
            points = []
            for slot, (temperature, density, sticking, acquisition) in enumerate(proposals):
                evaluation_index = first_index + slot
                points.append(
                    {
                        "evaluation_index": evaluation_index,
                        "electron_temperature_eV": temperature,
                        "reference_density_m3": density,
                        "electron_sticking_probability": sticking,
                        "acquisition": acquisition,
                        "status": "pending",
                        "result_json": str(output_dir / "batch_results" / f"evaluation_{evaluation_index:03d}.json"),
                    }
                )
            existing = {
                "batch_index": batch_index,
                "phase": phase,
                "status": "running",
                "started_unix_time": time.time(),
                "points": points,
            }
            batches.append(existing)
        state.update(
            status="running",
            optimization_fingerprint=fingerprint,
            active_batch=batch_index,
            batches=batches,
        )
        atomic_json(state_path, state)
        log_event(
            output_dir,
            "batch_started",
            batch_index=batch_index,
            phase=existing["phase"],
            evaluation_indices=[point["evaluation_index"] for point in existing["points"]],
        )
        _launch_batch(args, raw, output_dir, existing)
        _write_batches_csv(output_dir, batches)
        atomic_json(state_path, state)
        objectives = []
        for point in existing["points"]:
            result_path = Path(point["result_json"])
            if result_path.is_file():
                objectives.append(
                    float(json.loads(result_path.read_text(encoding="utf-8"))["objective"])
                )
        log_event(
            output_dir,
            "batch_completed",
            batch_index=batch_index,
            phase=existing["phase"],
            duration_s=existing.get("duration_s"),
            statuses=[point.get("status") for point in existing["points"]],
            objectives=objectives,
        )

    records = _records(config)
    validation_results = []
    if records:
        best = sorted(records, key=lambda item: float(item["objective"]))[: config.final_validation_count]
        validation_output = output_dir / "validation_runs"
        points = []
        for slot, record in enumerate(best):
            points.append(
                {
                    "evaluation_index": 10000 + int(record["evaluation_index"]),
                    "source_evaluation_index": int(record["evaluation_index"]),
                    "electron_temperature_eV": float(record["electron_temperature_eV"]),
                    "reference_density_m3": float(record["reference_density_m3"]),
                    "electron_sticking_probability": float(record["electron_sticking_probability"]),
                    "status": "pending",
                    "result_json": str(output_dir / "validation_results" / f"source_{int(record['evaluation_index']):03d}.json"),
                }
            )
        validation_batch = {
            "batch_index": total_batches,
            "phase": "validation",
            "status": "running",
            "started_unix_time": time.time(),
            "points": points,
        }
        _launch_batch(args, raw, output_dir, validation_batch, validation_output=validation_output)
        for point in points:
            path = Path(point["result_json"])
            if path.is_file():
                value = json.loads(path.read_text(encoding="utf-8"))
                value["source_evaluation_index"] = point["source_evaluation_index"]
                source = next(
                    item
                    for item in records
                    if int(item["evaluation_index"])
                    == point["source_evaluation_index"]
                )
                source_variance = max(float(source["objective_variance"]), 1.0e-12)
                repeat_variance = max(float(value["objective_variance"]), 1.0e-12)
                source_precision = 1.0 / source_variance
                repeat_precision = 1.0 / repeat_variance
                value["combined_objective"] = float(
                    (
                        source_precision * float(source["objective"])
                        + repeat_precision * float(value["objective"])
                    )
                    / (source_precision + repeat_precision)
                )
                value["combined_objective_variance"] = float(
                    1.0 / (source_precision + repeat_precision)
                )
                validation_results.append(value)
        atomic_json(output_dir / "validation_results.json", validation_results)

    best_confirmed = (
        min(validation_results, key=lambda item: float(item["combined_objective"]))
        if validation_results
        else None
    )
    final = {
        "status": "complete",
        "stop_reason": stop_reason,
        "optimization_fingerprint": fingerprint,
        "completed_evaluations": len(records),
        "batches": batches,
        "validation_results": validation_results,
        "best_evaluation": min(records, key=lambda item: float(item["objective"])) if records else None,
        "best_converged_evaluation": min(
            (item for item in records if item.get("field_converged")),
            key=lambda item: float(item["objective"]),
            default=None,
        ),
        "best_independently_repeated_evaluation": best_confirmed,
    }
    atomic_json(state_path, final)
    log_event(
        output_dir,
        "batch_optimizer_stopped",
        completed_evaluations=len(records),
        best_objective=(
            None
            if final["best_evaluation"] is None
            else final["best_evaluation"]["objective"]
        ),
    )
    return final


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "updated_forces_batch_optimization_config.json")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--evaluation-index", type=int)
    parser.add_argument("--temperature-eV", type=float)
    parser.add_argument("--density-m3", type=float)
    parser.add_argument("--sticking", type=float)
    parser.add_argument("--result-json", type=Path)
    parser.add_argument("--validation-output-dir", type=Path)
    args = parser.parse_args()
    if args.worker:
        required = (args.evaluation_index, args.temperature_eV, args.density_m3, args.sticking, args.result_json)
        if any(value is None for value in required):
            parser.error("worker mode requires evaluation parameters and --result-json")
        _worker(args)
    else:
        run_coordinator(args)


if __name__ == "__main__":
    main()
