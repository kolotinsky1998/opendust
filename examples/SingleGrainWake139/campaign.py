"""User-invoked Slurm submission. Pilot never starts follow-up calculations."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from common import HERE, complete, geometry, pilot, save
import controller


def accounting(job_id, count):
    """Return actual charged seconds or None while Slurm has not settled."""
    cmd = ["sacct", "-X", "-j", job_id, "-n", "-P", "--format=JobID,ElapsedRaw,State"]
    entries = {}
    if not shutil.which("sacct"):
        return None
    for line in subprocess.check_output(cmd, text=True).splitlines():
        fields = line.split("|")
        if len(fields) < 3 or not fields[0].startswith(job_id + "_"):
            continue
        name, sec, state = fields[:3]
        if not state.strip() or state.split()[0] not in {
            "COMPLETED",
            "TIMEOUT",
            "FAILED",
            "CANCELLED",
            "OUT_OF_MEMORY",
            "NODE_FAIL",
            "PREEMPTED",
            "BOOT_FAIL",
            "DEADLINE",
        }:
            continue
        if sec.isdigit() and name.split("_")[-1].isdigit():
            entries[name] = int(sec)
    return sum(entries.values()) if len(entries) == count else None


def status(root, *, wait=False):
    total = 0
    for f in sorted((root / "batches").glob("*.json")):
        batch = json.loads(f.read_text())
        if not batch.get("id"):
            raise SystemExit(f"Unconfirmed submission: check squeue and {f} before retrying.")
        if batch.get("elapsed") is None:
            elapsed = accounting(batch["id"], batch["count"])
            if wait:
                for delay in (5, 10, 15, 30, 60, 60, 60, 60):
                    if elapsed is not None:
                        break
                    print(f"Waiting {delay}s for sacct on array {batch['id']}", flush=True)
                    time.sleep(delay)
                    elapsed = accounting(batch["id"], batch["count"])
            if elapsed is None:
                raise SystemExit(f"Array {batch['id']} not settled in sacct. Retry later.")
            batch["elapsed"] = elapsed
            save(f, batch)
        if batch["phase"] in ("refine", "target"):
            total += batch["elapsed"]
    return total


def submit(root, jobs, args):
    for job in jobs:
        geometry(job)
    batch_id = str(time.time_ns())
    manifest = root / "manifests" / (batch_id + ".json")
    record = root / "batches" / manifest.name
    array = f"0-{len(jobs)-1}%{min(args.parallel,len(jobs))}"
    params = [
        "sbatch",
        "--parsable",
        f"--array={array}",
        f"--time={args.minutes}",
        f"--output={root}/logs/%A_%a.out",
        f"--error={root}/logs/%A_%a.err",
        "slurm_case.sh",
        str(root),
        str(manifest),
    ]
    print(f"{args.phase}: {len(jobs)} tasks, one GPU each, array {array}", flush=True)
    if args.dry_run:
        print(" ".join(params))
        print(json.dumps(jobs, indent=2))
        return
    save(manifest, jobs)
    batch = dict(phase=args.phase, count=len(jobs), reserved_s=args.minutes * 60 * len(jobs))
    save(record, batch)
    env = (
        controller.submission_env()
        if getattr(args, "controller_step", False)
        else dict(os.environ, OPENDUST_PYTHON=sys.executable)
    )
    proc = subprocess.run(params, cwd=HERE, env=env, capture_output=True, text=True)
    if proc.returncode:
        print(proc.stderr, file=sys.stderr)
        record.rename(record.with_suffix(".rejected"))
        raise SystemExit(proc.returncode)
    job_id = proc.stdout.strip().split(";")[0]
    if not job_id.isdigit():
        raise SystemExit(f"Unrecognised sbatch response {proc.stdout!r}. Check squeue.")
    save(record, dict(batch, id=job_id))
    print(f"array={job_id}, logs={root}/logs, manifest={manifest}", flush=True)
    return job_id


def main(args):
    target = args.phase == "target"
    start = getattr(args, "submit_controller", False)
    worker = getattr(args, "controller_step", False)
    after = getattr(args, "after_array", None)
    if (start or worker) and (not target or args.one_batch):
        raise SystemExit("The Slurm controller requires target mode without --one-batch.")
    if after and not worker:
        raise SystemExit("--after-array is internal to the Slurm controller.")
    if worker and (args.dry_run or not os.environ.get("SLURM_JOB_ID")):
        raise SystemExit("Use submit_controller.sh to start a Slurm controller.")
    root = (args.root or HERE / ("target_results" if target else "results")).resolve()
    if not target and (root / "target.json").exists():
        raise SystemExit("Use target for this production root.")
    if root.name == "smoke_only":
        raise SystemExit("Choose a separate production root.")
    if args.minutes < 1 or args.parallel < 1 or args.batch < 1:
        raise SystemExit("Positive minutes, parallelism and batch size required")
    if args.phase in ("target", "refine") and (
        not args.gpu_hours or not math.isfinite(args.gpu_hours) or args.gpu_hours <= 0
    ):
        raise SystemExit("Set --gpu-hours to a positive total budget for this campaign")
    if start and args.dry_run:
        controller.enqueue(root, args)
        return
    if not args.dry_run:
        for exe in ("sbatch",) if args.phase == "pilot" else ("sbatch", "sacct"):
            if not shutil.which(exe):
                raise SystemExit(f"{exe} unavailable. Use --dry-run for offline inspection.")
        (root / "logs").mkdir(exist_ok=True, parents=True)
        lock = (root / "controller.lock").open("a")
        try:
            # The initial CPU job may start before its submitter saves the receipt.
            fcntl.flock(lock, fcntl.LOCK_EX if worker else fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(
                "A controller already holds this campaign lock. Check the old process first."
            )
        controller.guard(root, worker)
    if start:
        controller.enqueue(root, args, controller.active_array(root))
        return
    if worker:
        status(root, wait=True)
        if after:
            controller.check_outputs(root, after)
    if args.phase == "pilot":
        jobs = [j for j in pilot() if not complete(root, j)]
        if not jobs:
            print("All six pilot outputs already available.")
            return
        if not args.dry_run:
            status(root)
        submit(root, jobs, args)
        return
    if target:
        from target import initialize, next_batch

        cfg = initialize(root, args.source.resolve(), commit=not args.dry_run)
        print(
            f"Target Qref/e = {cfg['q_e']:.4f} +/- {cfg['se_e']:.2f}, "
            f"{len(cfg['sources'])} preparations, {cfg['averaged_snapshots']} snapshots."
        )
    elif not all(complete(root, j) for j in pilot()):
        raise SystemExit("Pilot incomplete. Run submit_pilot.sh to fill missing tasks.")
    from analyse import report
    from refine import propose

    while True:
        spent = status(root)
        slots = int((args.gpu_hours * 3600 - spent) // (60 * args.minutes))
        print(f"Spent in this budget: {spent/3600:.3f} GPU h. Remaining reserved slots: {slots}")
        rows = report(root, write=not args.dry_run) if (root / "runs").exists() else []
        if slots < 1:
            print("Budget cannot reserve another full task. Unverified regions remain unresolved.")
            return
        if target:
            jobs, note = next_batch(root, rows, cfg, commit=not args.dry_run)
        else:
            jobs, note = propose(root, rows, commit=not args.dry_run)
        print(note, flush=True)
        if not jobs:
            return
        jobs = jobs[: min(slots, args.batch)]
        job_id = submit(root, jobs, args)
        if worker:
            controller.enqueue(root, args, job_id)
            return
        if args.dry_run or args.one_batch or (target and not args.auto):
            return
        print("Waiting for Slurm accounting. Ctrl+C stops this controller only.", flush=True)
        while True:
            time.sleep(45)
            ready = sum((root / "runs" / j["id"] / "done.json").exists() for j in jobs)
            print(
                f"{time.strftime('%H:%M:%S')} array {job_id}: {ready}/{len(jobs)} outputs ready",
                flush=True,
            )
            if accounting(job_id, len(jobs)) is not None:
                break
        if not all(complete(root, j) for j in jobs):
            raise SystemExit("Incomplete tasks. Inspect logs before resuming the same campaign.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["pilot", "refine", "target"])
    p.add_argument("--root", type=Path)
    p.add_argument("--source", type=Path, default=HERE / "results")
    p.add_argument(
        "--auto",
        action="store_true",
        help="continue target arrays automatically until budget exhausted",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--submit-controller", action="store_true", help="submit a chain of CPU planning jobs"
    )
    mode.add_argument("--controller-step", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--after-array", help=argparse.SUPPRESS)
    p.add_argument("--gpu-hours", type=float)
    p.add_argument(
        "--minutes", type=int, default=120, help="wall limit per job, used for reservations"
    )
    p.add_argument("--parallel", type=int, default=6)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--one-batch", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    main(p.parse_args())
