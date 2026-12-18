"""Short CPU planning jobs separated by whole-array Slurm dependencies."""
import json
import os
import subprocess
import sys
from pathlib import Path

from common import HERE, save


def submission_env():
    """Nested submissions must not inherit CPU-only JAX or parent job options."""
    env = os.environ.copy()
    for name in list(env):
        if name.startswith("SBATCH_") or name in {
            "JAX_PLATFORMS",
            "JAX_PLATFORM_NAME",
            "CUDA_VISIBLE_DEVICES",
            "SLURM_EXPORT_ENV",
            "SLURM_JOB_ID",
            "SLURM_JOBID",
            "SLURM_SUBMIT_DIR",
            "SLURM_JOB_DEPENDENCY",
            "SLURM_CPUS_PER_TASK",
            "SLURM_MEM_PER_NODE",
            "SLURM_MEM_PER_CPU",
            "SLURM_NTASKS",
            "SLURM_JOB_NAME",
            "SLURM_JOB_NODELIST",
        }:
            env.pop(name, None)
    env["OPENDUST_PYTHON"] = sys.executable
    return env


def live_ids():
    # %F is the base job ID for arrays and the job ID for ordinary jobs.
    result = subprocess.check_output(
        ["squeue", "--noheader", "--user", str(os.getuid()), "--format=%F"], text=True
    )
    return {s.strip() for s in result.splitlines() if s.strip().isdigit()}


def guard(root, worker):
    """Called under controller.lock, shared with interactive submitters."""
    path = root / "controller.json"
    previous = json.loads(path.read_text())["id"] if path.exists() else None
    if worker:
        if previous != os.environ.get("SLURM_JOB_ID") or not previous:
            raise SystemExit("Not the current Slurm controller for this campaign.")
    elif previous and previous in live_ids():
        raise SystemExit(f"Slurm controller {previous} is already active for {root}.")


def active_array(root):
    pending = []
    for path in sorted((root / "batches").glob("*.json")):
        record = json.loads(path.read_text())
        if not record.get("id"):
            raise SystemExit(f"Unconfirmed submission. Check squeue and {path} before resuming.")
        if record.get("elapsed") is None:
            pending.append(record["id"])
    if not pending:
        return None
    live = live_ids()
    active = [job for job in pending if job in live]
    if len(active) > 1:
        raise SystemExit(f"Multiple active arrays in {root}: {active}")
    return active[0] if active else None


def enqueue(root, args, after=None):
    log = root / "logs" / "controller-%j.log"
    cmd = [
        "sbatch",
        "--parsable",
        "--export=ALL",
        f"--chdir={HERE}",
        f"--output={log}",
        f"--error={log}",
        "--open-mode=append",
    ]
    if after:
        if not after.isdigit():
            raise ValueError("invalid array ID")
        cmd += [f"--dependency=afterany:{after}", "--kill-on-invalid-dep=yes"]
    cmd += [
        "slurm_controller.sh",
        str(HERE),
        "--source",
        str(args.source.resolve()),
        "--root",
        str(root),
        "--gpu-hours",
        str(args.gpu_hours),
        "--parallel",
        str(args.parallel),
        "--batch",
        str(args.batch),
        "--minutes",
        str(args.minutes),
    ]
    if after:
        cmd += ["--after-array", after]
    if args.dry_run:
        import shlex

        print(shlex.join(cmd))
        return
    proc = subprocess.run(cmd, cwd=HERE, env=submission_env(), capture_output=True, text=True)
    job = proc.stdout.strip().split(";")[0]
    if proc.returncode or not job.isdigit():
        stage = f"Controller after array {after}" if after else "Initial controller"
        detail = (proc.stderr + "\n" + proc.stdout).strip()
        if proc.returncode and "Batch job submission failed" in detail and not job.isdigit():
            raise SystemExit(f"{stage} rejected by sbatch.\n{detail}")
        raise SystemExit(f"{stage} submission unconfirmed. Check squeue before retrying.\n{detail}")
    logfile = str(log).replace("%j", job)
    save(root / "controller.json", dict(id=job, after_array=after, log=logfile))
    print(f"controller={job} after_array={after or '-'} log={logfile}", flush=True)


def check_outputs(root, array):
    """Account even failed arrays, but never let missing rows trigger a retry loop."""
    from common import complete

    for file in sorted((root / "batches").glob("*.json"), reverse=True):
        record = json.loads(file.read_text())
        if record.get("id") != array:
            continue
        jobs = json.loads((root / "manifests" / file.name).read_text())
        bad = [j["id"] for j in jobs if not complete(root, j)]
        if bad or len(jobs) != record["count"]:
            raise SystemExit(
                f"Array {array} incomplete: {bad}. Inspect {root}/logs and resume manually."
            )
        return
    raise SystemExit(f"Missing batch receipt for {array}")
