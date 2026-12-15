#!/usr/bin/env python3
"""Run asynchronous three-GPU BO with four constant-field balance stages."""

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


def _json_default(value: Any):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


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


def raw_config(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    base = path.resolve().parent
    for name in ("output_dir", "experimental_force_csv"):
        item = Path(value[name]).expanduser()
        value[name] = str(item.resolve() if item.is_absolute() else (base / item).resolve())
    return value


def sobol_initial_design(raw: dict[str, Any]) -> list[tuple[float, float]]:
    count = int(raw["sobol_initial_points"])
    sampler = stats.qmc.Sobol(d=2, scramble=True, seed=int(raw["base_seed"]))
    unit = sampler.random_base2(math.ceil(math.log2(count)))[:count]
    lower_t, upper_t = map(float, raw["temperature_bounds_eV"])
    lower_n, upper_n = map(math.log10, raw["density_bounds_m3"])
    return [
        (
            lower_t + row[0] * (upper_t - lower_t),
            10.0 ** (lower_n + row[1] * (upper_n - lower_n)),
        )
        for row in unit
    ]


def _scaled(raw: dict[str, Any], temperature: float, density: float) -> np.ndarray:
    from bayesian_optimization import scale_parameters

    return scale_parameters(
        temperature,
        density,
        tuple(raw["temperature_bounds_eV"]),
        tuple(raw["density_bounds_m3"]),
    )


def propose_async_gp_point(
    raw: dict[str, Any],
    records: list[dict[str, Any]],
    pending: list[dict[str, Any]],
    proposal_ordinal: int,
) -> tuple[float, float, float]:
    """Propose one 2-D point, conditioning on running points as mean fantasies."""
    from bayesian_optimization import (
        HeteroscedasticGP,
        propose_noisy_expected_improvement,
        unscale_parameters,
    )

    if len(records) < 2:
        raise RuntimeError("at least two completed evaluations are required for GP BO")
    points = np.asarray(
        [
            _scaled(
                raw,
                float(record["electron_temperature_eV"]),
                float(record["reference_density_m3"]),
            )
            for record in records
        ]
    )
    values = np.asarray([float(record["objective"]) for record in records])
    variances = np.asarray(
        [max(float(record["objective_variance"]), 1.0e-12) for record in records]
    )
    occupied = [*points]
    gp = HeteroscedasticGP().fit(points, values, variances)
    # Kriging-believer fantasies prevent an idle worker from duplicating points
    # that are still being evaluated by the other two GPUs.
    for item in pending:
        point = _scaled(
            raw,
            float(item["electron_temperature_eV"]),
            float(item["reference_density_m3"]),
        )
        mean, variance = gp.predict(point[None, :])
        points = np.vstack((points, point))
        values = np.append(values, float(mean[0]))
        variances = np.append(variances, max(float(variance[0]), 1.0e-12))
        occupied.append(point)
        gp = HeteroscedasticGP().fit(points, values, variances)

    incumbent = float(min(float(record["objective"]) for record in records))
    selected = None
    acquisition = 0.0
    for attempt in range(96):
        candidate, candidate_acquisition, _ = propose_noisy_expected_improvement(
            gp,
            incumbent,
            seed=int(raw["base_seed"]) + 7919 * proposal_ordinal + attempt,
            candidate_count=int(raw["acquisition_candidates"]),
            fantasies=int(raw["acquisition_fantasies"]),
        )
        distance = min(float(np.linalg.norm(candidate - point)) for point in occupied)
        if distance > 1.0e-3:
            selected = candidate
            acquisition = float(candidate_acquisition)
            break
    if selected is None:
        sampler = stats.qmc.Sobol(
            d=2,
            scramble=True,
            seed=int(raw["base_seed"]) + 3571 * proposal_ordinal,
        )
        candidates = sampler.random_base2(12)
        occupied_array = np.asarray(occupied)
        distance = np.min(
            np.linalg.norm(candidates[:, None, :] - occupied_array[None, :, :], axis=2),
            axis=1,
        )
        selected = candidates[int(np.argmax(distance))]
    temperature, density = unscale_parameters(
        selected,
        tuple(raw["temperature_bounds_eV"]),
        tuple(raw["density_bounds_m3"]),
    )
    return temperature, density, acquisition


def worker_command(args: argparse.Namespace, point: dict[str, Any]) -> list[str]:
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
        "--result-json",
        str(point["result_json"]),
    ]
    if args.smoke:
        command.append("--smoke")
    if point.get("validation_output_dir"):
        command.extend(("--validation-output-dir", point["validation_output_dir"]))
    return command


def worker(args: argparse.Namespace) -> None:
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
        1.0,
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


def records_for(config) -> list[dict[str, Any]]:
    from run_bayesian_optimization import discover_evaluations, write_evaluations_csv

    records = discover_evaluations(config)
    write_evaluations_csv(config, records)
    return records


def write_schedule_csv(output_dir: Path, points: list[dict[str, Any]]) -> None:
    rows = []
    for point in points:
        rows.append(
            {
                name: point.get(name, "")
                for name in (
                    "proposal_ordinal",
                    "evaluation_index",
                    "phase",
                    "status",
                    "gpu_slot",
                    "electron_temperature_eV",
                    "reference_density_m3",
                    "acquisition",
                    "started_unix_time",
                    "finished_unix_time",
                    "duration_s",
                    "returncode",
                    "retry_count",
                )
            }
        )
    if not rows:
        return
    path = output_dir / "async_schedule.csv"
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _launch(
    args: argparse.Namespace,
    output_dir: Path,
    point: dict[str, Any],
    slot: int,
) -> tuple[subprocess.Popen, Any]:
    logs = output_dir / "worker_logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / f"evaluation_{int(point['evaluation_index']):03d}_gpu_{slot}.log"
    stream = log_path.open("a", encoding="utf-8")
    env = os.environ.copy()
    env.pop("JAX_PLATFORMS", None)
    env["CUDA_VISIBLE_DEVICES"] = str(slot)
    process = subprocess.Popen(
        worker_command(args, point),
        cwd=HERE,
        env=env,
        stdout=stream,
        stderr=subprocess.STDOUT,
        text=True,
    )
    point.update(
        status="running",
        gpu_slot=slot,
        pid=process.pid,
        log=str(log_path),
        started_unix_time=time.time(),
    )
    log_event(
        output_dir,
        "async_evaluation_started",
        evaluation_index=point["evaluation_index"],
        proposal_ordinal=point["proposal_ordinal"],
        phase=point["phase"],
        gpu_slot=slot,
        electron_temperature_eV=point["electron_temperature_eV"],
        reference_density_m3=point["reference_density_m3"],
    )
    return process, stream


def _new_point(
    raw: dict[str, Any],
    design: list[tuple[float, float]],
    records: list[dict[str, Any]],
    pending: list[dict[str, Any]],
    proposal_ordinal: int,
    evaluation_index: int,
    output_dir: Path,
) -> dict[str, Any]:
    if proposal_ordinal < len(design):
        temperature, density = design[proposal_ordinal]
        acquisition = 0.0
        phase = "sobol"
    else:
        temperature, density, acquisition = propose_async_gp_point(
            raw, records, pending, proposal_ordinal
        )
        phase = "gp"
    return {
        "proposal_ordinal": proposal_ordinal,
        "evaluation_index": evaluation_index,
        "phase": phase,
        "status": "pending",
        "electron_temperature_eV": temperature,
        "reference_density_m3": density,
        "electron_sticking_probability": 1.0,
        "acquisition": acquisition,
        "retry_count": 0,
        "result_json": str(
            output_dir / "async_results" / f"evaluation_{evaluation_index:03d}.json"
        ),
    }


def run_coordinator(args: argparse.Namespace) -> dict[str, Any]:
    # Do not let the coordinator reserve GPU memory; only its three children use JAX.
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from run_bayesian_optimization import optimization_fingerprint
    from simulation import load_config, smoke_config

    config = load_config(args.config)
    if args.smoke:
        config = smoke_config(config)
    raw = raw_config(args.config)
    raw.update(
        output_dir=str(config.output_dir),
        acquisition_candidates=config.acquisition_candidates,
        acquisition_fantasies=config.acquisition_fantasies,
        sobol_initial_points=config.sobol_initial_points,
    )
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = optimization_fingerprint(config)
    state_path = output_dir / "async_optimizer_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
    if state.get("optimization_fingerprint") not in {None, fingerprint}:
        raise RuntimeError(
            "existing asynchronous optimizer state has a different fingerprint; "
            "use a new output directory or restore its matching configuration"
        )
    points = list(state.get("points", []))
    # Count the initial snapshot only, so a restart cannot add another budget.
    imported_count = sum(point.get("phase") == "imported" for point in points)
    limit = config.evaluation_limit(imported_count)
    raw["max_evaluations"] = limit
    for point in points:
        if point.get("status") == "running":
            point["status"] = "pending"
    design_path = output_dir / "sobol_design.json"
    if design_path.is_file():
        payload = json.loads(design_path.read_text(encoding="utf-8"))
        if payload.get("optimization_fingerprint") != fingerprint:
            raise RuntimeError("Sobol design fingerprint does not match configuration")
        design = [tuple(map(float, row)) for row in payload["points"]]
    else:
        design = sobol_initial_design(raw)
        atomic_json(
            design_path,
            {"optimization_fingerprint": fingerprint, "points": design},
        )

    log_event(
        output_dir,
        "async_optimizer_started",
        workers=3,
        maximum_evaluations=limit,
        imported_evaluations=imported_count,
        sobol_initial_points=len(design),
        dimensions=["electron_temperature_eV", "log10_reference_density_m3"],
        temperature_bounds_eV=config.temperature_bounds_eV,
        density_bounds_m3=config.density_bounds_m3,
        electron_sticking_probability=1.0,
        particle_count=config.particle_count,
        inner_iterations=config.inner_iterations,
        field_model=config.field_model,
        objective="normalized_profile_debiased" if config.normalized_profile_objective else "horizontal_only",
    )
    started = time.monotonic()
    active: dict[int, tuple[dict[str, Any], subprocess.Popen, Any]] = {}
    proposal_ordinal = max((int(item["proposal_ordinal"]) for item in points), default=-1) + 1
    evaluation_index = max((int(item["evaluation_index"]) for item in points), default=-1) + 1
    stop_reason = "maximum_evaluations"
    guard_active = False

    while True:
        records = records_for(config)
        completed = len(records)
        if completed >= limit and not active:
            break
        completed_durations = [
            float(point["duration_s"])
            for point in points
            if point.get("status") == "complete" and point.get("duration_s")
        ]
        remaining = config.slurm_wall_time_s - (time.monotonic() - started)
        one_runtime = (
            max(completed_durations)
            if completed_durations
            else config.initial_runtime_reserve_s
        )
        required = (
            config.runtime_multiplier * one_runtime
            + one_runtime
            + config.shutdown_reserve_s
        )
        if remaining < required:
            guard_active = True
            stop_reason = "wall_time_guard"

        free_slots = [slot for slot in range(3) if slot not in active]
        for slot in free_slots:
            if guard_active or completed + len(active) >= limit:
                break
            queued = next(
                (point for point in points if point.get("status") == "pending"), None
            )
            if queued is None:
                running_points = [item[0] for item in active.values()]
                queued = _new_point(
                    raw,
                    design,
                    records,
                    running_points,
                    proposal_ordinal,
                    evaluation_index,
                    output_dir,
                )
                points.append(queued)
                proposal_ordinal += 1
                evaluation_index += 1
            process, stream = _launch(args, output_dir, queued, slot)
            active[slot] = (queued, process, stream)
            state.update(
                status="running",
                optimization_fingerprint=fingerprint,
                points=points,
                active_gpu_slots=sorted(active),
            )
            atomic_json(state_path, state)
            write_schedule_csv(output_dir, points)

        if not active:
            break
        finished_slots = [
            slot for slot, (_, process, _) in active.items() if process.poll() is not None
        ]
        if not finished_slots:
            time.sleep(2.0)
            continue
        for slot in finished_slots:
            point, process, stream = active.pop(slot)
            stream.close()
            returncode = int(process.returncode)
            result_path = Path(point["result_json"])
            point["returncode"] = returncode
            point["finished_unix_time"] = time.time()
            point["duration_s"] = point["finished_unix_time"] - point["started_unix_time"]
            if returncode == 0 and result_path.is_file():
                point["status"] = "complete"
                result = json.loads(result_path.read_text(encoding="utf-8"))
                log_event(
                    output_dir,
                    "async_evaluation_completed",
                    evaluation_index=point["evaluation_index"],
                    gpu_slot=slot,
                    duration_s=point["duration_s"],
                    objective=result.get("objective"),
                    field_converged=result.get("field_converged"),
                )
            elif int(point.get("retry_count", 0)) < 1:
                point["retry_count"] = int(point.get("retry_count", 0)) + 1
                point["status"] = "pending"
                log_event(
                    output_dir,
                    "async_evaluation_retry_queued",
                    evaluation_index=point["evaluation_index"],
                    gpu_slot=slot,
                    returncode=returncode,
                )
            else:
                point["status"] = "failed"
                log_event(
                    output_dir,
                    "async_evaluation_failed",
                    evaluation_index=point["evaluation_index"],
                    gpu_slot=slot,
                    returncode=returncode,
                    log=point.get("log"),
                )
            write_schedule_csv(output_dir, points)
            state.update(points=points, active_gpu_slots=sorted(active))
            atomic_json(state_path, state)

    records = records_for(config)
    final = {
        "status": "complete" if len(records) >= limit else "stopped",
        "stop_reason": stop_reason,
        "optimization_fingerprint": fingerprint,
        "completed_evaluations": len(records),
        "points": points,
        "best_evaluation": (
            min(records, key=lambda item: float(item["objective"])) if records else None
        ),
    }
    atomic_json(state_path, final)
    log_event(
        output_dir,
        "async_optimizer_stopped",
        completed_evaluations=len(records),
        stop_reason=stop_reason,
        best_objective=(
            None if final["best_evaluation"] is None else final["best_evaluation"]["objective"]
        ),
    )
    return final


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=HERE / "async_constant_optimization_config.json",
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--evaluation-index", type=int)
    parser.add_argument("--temperature-eV", type=float)
    parser.add_argument("--density-m3", type=float)
    parser.add_argument("--result-json", type=Path)
    parser.add_argument("--validation-output-dir", type=Path)
    args = parser.parse_args()
    if args.worker:
        required = (
            args.evaluation_index,
            args.temperature_eV,
            args.density_m3,
            args.result_json,
        )
        if any(value is None for value in required):
            parser.error("worker mode requires evaluation parameters and --result-json")
        worker(args)
    else:
        run_coordinator(args)


if __name__ == "__main__":
    main()
