"""Compare run-to-run scatter with within-run block SEM for matched trajectories."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import stdev

from scipy.stats import chi2


def compare(directories, output):
    seeds = set()
    reference = None
    samples = {}
    for directory in directories:
        meta = json.loads((directory / "structure.json").read_text())
        simulation = meta["simulation"].copy()
        seed = simulation.pop("seed")
        if seed in seeds:
            raise ValueError(f"duplicate production seed {seed} in {directory}")
        seeds.add(seed)
        if meta["status"] != "complete":
            raise ValueError(f"incomplete run in {directory}")
        settings = [meta[k] for k in ("plasma", "dust_particles", "dust_material",
                                      "chain_substeps", "burn_in_step", "background_fingerprint",
                                      "reference", "smoke")] + [simulation]
        if reference is not None and reference != settings:
            raise ValueError(f"background or run settings differ in {directory}")
        reference = settings
        series = {}
        with (directory / "chain_substep_summary.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                key = (int(row["block_steps"]), row["force"], row["component"],
                       int(row["particle_id"]), int(row["blocks"]))
                mean, sem = float(row["substep_mean_N"]), float(row["substep_sem_N"])
                if key in series or not math.isfinite(mean) or not math.isfinite(sem) or sem <= 0:
                    raise ValueError(f"duplicate or invalid summary for {key} in {directory}")
                series[key] = mean, sem
        if not series or (samples and samples.keys() != series.keys()):
            raise ValueError(f"inconsistent summary rows in {directory}")
        for key, value in series.items():
            samples.setdefault(key, []).append(value)

    n = len(seeds)
    if n < 2:
        raise ValueError("at least two independent runs are required")
    df = n - 1
    lower, upper = chi2.ppf([.025, .975], df)
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("block_steps", "force", "component", "particle_id", "blocks", "runs",
                         "mean_N", "between_run_sd_N", "rms_reported_sem_N", "sd_to_sem",
                         "weighted_scale", "scale_ci95_low", "scale_ci95_high"))
        for key, pairs in sorted(samples.items()):
            means, sems = zip(*pairs)
            sd = stdev(means)
            rms = math.sqrt(sum(s*s for s in sems) / n)
            weights = [1/s**2 for s in sems]
            center = sum(m*w for m, w in zip(means, weights)) / sum(weights)
            q = sum(((m-center)/s)**2 for m, s in pairs)
            writer.writerow((*key, n, sum(means)/n, sd, rms, sd/rms, math.sqrt(q/df),
                             math.sqrt(q/upper), math.sqrt(q/lower)))
    print(f"{n} runs; seeds {sorted(seeds)}; {len(samples)} comparisons saved to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+", help="One result directory per seed")
    parser.add_argument("--output", type=Path, default=Path("repeat_calibration.csv"))
    args = parser.parse_args()
    compare(args.directories, args.output)
