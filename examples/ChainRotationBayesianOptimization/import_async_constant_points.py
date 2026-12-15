#!/usr/bin/env python3
"""Re-score completed constant-field simulations and initialize a signed-radial run."""

import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
from dataclasses import asdict, replace
from pathlib import Path

if __name__ == "__main__":
    os.environ["JAX_PLATFORMS"] = "cpu"

from run_async_constant_optimization import (
    _new_point,
    atomic_json,
    raw_config,
    sobol_initial_design,
    write_schedule_csv,
)
from run_bayesian_optimization import (
    analyze_evaluation,
    optimization_fingerprint,
    write_evaluations_csv,
)
from simulation import (
    artifact_prefix,
    config_payload,
    evaluation_case,
    load_config,
    smoke_config,
)

HERE = Path(__file__).resolve().parent
DEFAULT_SOURCE = HERE / "results_async_constant_substeps_2p17"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def comparable_settings(settings):
    # The CSV is checked by content. Projection, bootstrap and scheduling are
    # downstream of the four simulated stages.
    ignored = {
        "output_dir",
        "experimental_force_csv",
        "project_normal_xy",
        "normalized_profile_objective",
        "temperature_bounds_eV",
        "density_bounds_m3",
        "bootstrap_replicates",
        "acquisition_candidates",
        "acquisition_fantasies",
        "slurm_wall_time_s",
        "initial_runtime_reserve_s",
        "runtime_multiplier",
        "shutdown_reserve_s",
        "max_evaluations",
        "count_imported_in_budget",
        "minimum_evaluations_before_stopping",
        "gp_evaluations",
    }
    return {k: v for k, v in settings.items() if k not in ignored}


def copy_stages(config, directory, manifest, case, expected, csv_hash):
    final = int(manifest["final_iteration"])
    if (
        directory.name != case.name
        or manifest["case"] != asdict(case)
        or final != config.inner_iterations
        or manifest["final_stage_prefix"] != artifact_prefix(config, case, final).name
    ):
        raise ValueError(f"{directory}: inconsistent case or final stage")
    destination = config.output_dir / "evaluations" / case.name
    destination.mkdir(parents=True)
    parent = None
    duration = 0.0
    for iteration in range(1, final + 1):
        prefix = artifact_prefix(config, case, iteration)
        metadata_path = directory / prefix.with_suffix(".json").name
        meta = read_json(metadata_path)
        actual = comparable_settings(meta["config"])
        different = sorted(
            k
            for k in expected.keys() | actual.keys()
            if k not in expected or k not in actual or expected[k] != actual[k]
        )
        if different:
            raise ValueError(
                f"{metadata_path}: incompatible settings: {', '.join(different)}"
            )
        if (
            meta["experimental_sha256"] != csv_hash
            or meta["case"] != manifest["case"]
            or meta["status"] != "complete"
            or meta["iteration"] != iteration
            or meta["parent"] != parent
        ):
            raise ValueError(
                f"{metadata_path}: experiment, case or stage chain mismatch"
            )
        parent = meta["fingerprint"]
        duration += float(meta["stage_duration_s"])
        shutil.copy2(metadata_path, destination)
        shutil.copy2(directory / prefix.with_suffix(".npz").name, destination)
    shutil.copy2(directory / "evaluation_manifest.json", destination)
    return duration


def import_points(source, config_path, smoke=False):
    config = load_config(config_path)
    if smoke:
        config = smoke_config(config)
    if not (
        config.project_normal_xy
        and config.substep_orbit_forces
        and config.horizontal_objective_only
        and config.field_model == "constant"
    ):
        raise ValueError(
            "expected the signed-radial, substep, horizontal constant-field preset"
        )
    source = source.resolve()
    target = config.output_dir.resolve()
    fingerprint = optimization_fingerprint(config)
    if source == target:
        raise ValueError("source and destination must be different")
    receipt = target / "imported_points.json"
    if receipt.is_file():
        previous = read_json(receipt)
        if (
            previous["source"] == str(source)
            and previous["optimization_fingerprint"] == fingerprint
            and (target / "async_optimizer_state.json").is_file()
        ):
            print(
                f"Already initialized from {source} with {len(previous['indices'])} points."
            )
            return previous
    if target.exists() and any(target.iterdir()):
        raise ValueError(f"{target}: destination already contains a run")
    directories = sorted((source / "evaluations").glob("evaluation_*"))
    if not directories:
        raise ValueError(f"{source}: no evaluations/evaluation_* directories found")
    raw = raw_config(config_path)
    raw["sobol_initial_points"] = config.sobol_initial_points
    completed = []
    skipped = []
    for directory in directories:
        path = directory / "evaluation_manifest.json"
        manifest = read_json(path) if path.is_file() else {}
        if manifest.get("status") == "complete":
            completed.append((directory, manifest))
        else:
            skipped.append(directory.name)
    limit = config.evaluation_limit(len(completed))
    if not completed or len(completed) > limit:
        raise ValueError(
            f"found {len(completed)} completed evaluations for a budget of {limit}"
        )
    # The expanded box would produce an entirely new Sobol design. Seed the
    # GP directly when the imported observations suffice to fit it.
    warm_gp = config.normalized_profile_objective and len(completed) >= 2
    design = [] if warm_gp else sobol_initial_design(raw)
    expected = comparable_settings(
        json.loads(json.dumps(config_payload(config), default=str))
    )
    csv_hash = hashlib.sha256(config.experimental_force_csv.read_bytes()).hexdigest()
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=target.parent, prefix=".import-points-"
    ) as tmp:
        staging = Path(tmp) / "run"
        staged_config = replace(config, output_dir=staging)
        points, records = [], []
        indices, used_design = set(), set()
        next_gp = len(design)
        for directory, manifest in completed:
            item = manifest["case"]
            index = int(item["index"])
            temperature, density = (
                item["electron_temperature_eV"],
                item["reference_density_m3"],
            )
            for value, (lower, upper) in (
                (temperature, config.temperature_bounds_eV),
                (density, config.density_bounds_m3),
            ):
                # log10/exp round-trips can move boundary points by a few ulps.
                if not lower * (1 - 1e-12) <= value <= upper * (1 + 1e-12):
                    raise ValueError(f"{directory}: point outside destination bounds")
            case = evaluation_case(config, index, temperature, density, 1.0)
            if index in indices:
                raise ValueError(f"{directory}: duplicate evaluation index {index}")
            indices.add(index)
            duration = copy_stages(
                staged_config, directory, manifest, case, expected, csv_hash
            )
            record = analyze_evaluation(config, case, duration, artifact_root=staging)
            if not all(
                math.isfinite(record[k])
                for k in ("objective", "objective_variance", "radial_gradient_V_m2")
            ):
                raise ValueError(f"{directory}: nonfinite re-scored result")
            records.append(record)
            ordinal = next(
                (
                    i
                    for i, (t, n) in enumerate(design)
                    if i not in used_design
                    and math.isclose(t, temperature, rel_tol=1e-12)
                    and math.isclose(n, density, rel_tol=1e-12)
                ),
                None,
            )
            if ordinal is None:
                ordinal = next_gp
                next_gp += 1
            else:
                used_design.add(ordinal)
            result = Path("async_results") / f"evaluation_{index:03d}.json"
            atomic_json(staging / result, record)
            points.append(
                dict(
                    proposal_ordinal=ordinal,
                    evaluation_index=index,
                    phase="imported",
                    status="complete",
                    duration_s=duration,
                    electron_temperature_eV=temperature,
                    reference_density_m3=density,
                    electron_sticking_probability=1.0,
                    retry_count=0,
                    result_json=str(target / result),
                )
            )
            print(f"Re-scored {case.name}: J_xy={record['objective']:.7g}", flush=True)
        next_index = max(indices) + 1
        for ordinal in range(len(design)):
            if ordinal not in used_design and len(points) < limit:
                points.append(
                    _new_point(raw, design, records, [], ordinal, next_index, target)
                )
                next_index += 1

        report = dict(
            source=str(source),
            indices=sorted(indices),
            skipped=skipped,
            optimization_fingerprint=fingerprint,
        )
        atomic_json(staging / receipt.name, report)
        atomic_json(
            staging / "sobol_design.json",
            dict(optimization_fingerprint=fingerprint, points=design),
        )
        atomic_json(
            staging / "async_optimizer_state.json",
            dict(
                optimization_fingerprint=fingerprint,
                status="ready",
                points=points,
                completed_evaluations=len(records),
                active_gpu_slots=[],
            ),
        )
        write_evaluations_csv(
            staged_config, sorted(records, key=lambda r: r["evaluation_index"])
        )
        write_schedule_csv(staging, points)
        staging.rename(target)
    print(
        f"Imported {len(indices)} completed points, skipped {len(skipped)} unfinished. "
        f"Remaining budget: {limit - len(indices)}. Output: {target}"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=HERE / "async_constant_optimization_config.json"
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    import_points(args.source, args.config, args.smoke)
