# Chain-rotation Bayesian optimization

This directory contains a workflow independent from `ChainRotationExperiment`.
It calibrates electron temperature and quasineutral density against the measured
tangential and normal forces of the rotating eight-particle chain.

Each plasma evaluation performs six OpenDust stages: a constant-field Mach 0.5
preparation followed by five constrained quadratic-field iterations. Production
runs always use 131072 superions. The optimizer uses a heteroscedastic
Matérn-5/2 Gaussian process and noisy expected improvement. It may complete up
to 64 plasma evaluations, but stops earlier when the 72-hour guard or the
three-step low-improvement criterion is reached.

## Vertical-force optimization mode

`vertical_optimization_config.json` extends this same workflow; it is not a
separate plasma model. It adds electron sticking probability as a third BO
coordinate, a bootstrap-standardized vertical-force component, and a relaxed
6--12-stage quadratic-field iteration. The legacy `optimization_config.json`
and `results/` are unchanged. The extended mode writes to `results_vertical/`
and uses one GPU for at most seven days.

The bundled `experiment2_marker13_mean_rotation_frame.csv` is the measured
force table with ±1σ uncertainties. `rotation_summary.csv` is intentionally not
used because it contains no force uncertainties.

## Domain

The quadratic field starts 0.5 mm before the upstream particle and ends 1.5 mm
after the downstream particle. The cylinder adds a constant-field interval of
one electron Debye length upstream and two lengths downstream. Thus

```text
H = chain span + 2.0 mm + 3 lambda_De
R = maximum centered particle radius + 1.5 lambda_De
```

There is no minimum `8 lambda_De` height. The quadratic maximum must be after
the midpoint of the dust chain and inside the active quadratic interval.

## Local exponential-field optimization

`local_exponential_optimization_config.json` defines a separate constrained
search around the former evaluations 42 and 52.  The tail-safe restart writes
only to `results_exponential_local_tail_safe/` and does not reuse earlier local
objective values.  The
three search coordinates are

```text
4.0 <= Te <= 4.4 eV
2.4e14 <= n0 <= 4.2e14 m^-3  (logarithmic GP coordinate)
0.85 <= se <= 1.0
```

The axial field is positive, increasing, and concave down:

```text
E(z) = E_infinity - A exp(-(z-z_reference)/L),  0.2 mm <= L <= 5 mm
```

It is clamped to constant endpoint values outside the same active interval as
the quadratic workflow.  Every field fit additionally enforces
`E(z_8) >= E_required(z_8) + 1 sigma`; because the exponential amplitude is
positive, the field continues to increase from the last particle to the end of
the active interval.  A confirmation stage that violates this one-sided tail
condition is not physically acceptable.  Each converged point receives one additional frozen-
field confirmation stage with an independent seed.  The outer optimizer uses
the horizontal force score as its objective and treats RMS vertical imbalance
below 2% of `mg` and maximum imbalance below 5% of `mg` as probabilistic
constraints.  The old SEM-normalized vertical score remains diagnostic only.

Submit or resume this mode with:

```bash
cd /home/avtimofeev/developing_opendust/opendust
module load cuda/12.9
source /path/to/environment/bin/activate
python -m pip install -e .
cd examples/ChainRotationBayesianOptimization
export OPENDUST_PYTHON="$(command -v python)"
./submit_local_exponential_optimization.sh
```

No CUDA pair-force rebuild is required for this Python-only field model unless
the checkout, CUDA/JAX environment, or GPU architecture also changed.  The job
uses one `rocky` GPU for at most seven days and runs
`postprocess_local_exponential.py` after optimization.

Before submitting, the complete local workflow can be exercised on CPU with:

```bash
JAX_PLATFORMS=cpu python run_local_exponential_optimization.py --smoke
MPLBACKEND=Agg python postprocess_local_exponential.py --smoke
```

Smoke artifacts are isolated in `results_exponential_local_tail_safe/smoke/`; production
checkpoints are therefore neither read nor overwritten.

## Local inspection and smoke run

```bash
python run_bayesian_optimization.py --describe-initial-geometry
JAX_PLATFORMS=cpu python run_bayesian_optimization.py --smoke
JAX_PLATFORMS=cpu python postprocess.py --smoke
```

Smoke mode still runs all six inner stages, but only one plasma point, 64 ions,
short histories, 32 bootstrap replicates, and a small diagnostic grid.

## Slurm

Activate the OpenDust CUDA environment and submit the single job:

```bash
./submit_slurm.sh
```

The job uses account `proj_1827`, partition `rocky`, one GPU, and a three-day
wall-time. It runs postprocessing after optimization in the same job. Repeating
the submission resumes compatible completed stages and evaluations.

For the vertical-force mode, inspect the GPU architecture in the existing
cluster checkout:

```bash
cd /home/avtimofeev/developing_opendust/opendust
module load cuda/12.9
srun --account=proj_1827 --partition=rocky --gres=gpu:1 --time=00:10:00 \
  nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader
```

Activate the OpenDust environment and refresh its editable installation:

```bash
source /path/to/environment/bin/activate
python -m pip install -e .
```

The vertical changes are Python-only and do not alter the CUDA pair kernel ABI.
Rebuild the shared library when the checkout, JAX/CUDA environment, or GPU
architecture changed:

```bash
python scripts/build_cuda_pair_forces.py --cuda-arch 70  # V100
# or
python scripts/build_cuda_pair_forces.py --cuda-arch 80  # A100
```

Verify the GPU backend and CUDA FFI from an allocation:

```bash
srun --account=proj_1827 --partition=rocky --gres=gpu:1 --time=00:10:00 \
  python -c 'import jax; print(jax.devices()); assert jax.default_backend()=="gpu"; from opendust_jax import cuda_pair_forces_available; assert cuda_pair_forces_available()'
```

Submit or resume the weekly optimization:

```bash
cd /home/avtimofeev/developing_opendust/opendust/examples/ChainRotationBayesianOptimization
export OPENDUST_PYTHON="$(command -v python)"
./submit_vertical_optimization.sh
```

Monitor or cancel it with `squeue -u "$USER"`, `tail -f slurm-<job_id>.out`,
or `scancel <job_id>`.

## Updated-force synchronous three-GPU optimization

`updated_forces_batch_optimization_config.json` is a separate broad search for
the updated experimental force table.  It uses a downstream-vertex quadratic
field, the combined objective `(J_tangential + J_normal + J_vertical) / 3`, 12
Sobol evaluations followed by up to 60 GP evaluations, and strict synchronous
batches of three.  Results are written to `results_updated_forces_batch/`; old
optimization directories are not modified.

The updated input snapshot uses dust diameter `5.17e-6 m` (radius
`2.585e-6 m`).  The charging area, floating-potential charge estimate, dust
mass, gravity force, and vertical-force normalization are all derived from this
diameter.  For density `1490 kg/m^3`, the mass is
`1.078093729345213e-13 kg` and `m_d g = 1.057609948487654e-12 N`.

The Slurm allocation is one task on one `rocky` node with three GPUs for one
week.  Check that a suitable node exposes three devices:

```bash
srun --account=proj_1827 --partition=rocky --gres=gpu:3 --time=00:10:00 \
  nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader
```

Activate the environment and refresh the editable installation:

```bash
cd /home/avtimofeev/developing_opendust/opendust
module load cuda/12.9
source /path/to/environment/bin/activate
python -m pip install -e .
```

The CUDA pair-force source is unchanged.  Rebuild only after changing the
checkout, Python/JAX/CUDA environment, or GPU architecture:

```bash
python scripts/build_cuda_pair_forces.py --cuda-arch 70  # V100
# or
python scripts/build_cuda_pair_forces.py --cuda-arch 80  # A100
```

Submit or resume the same output directory:

```bash
cd /home/avtimofeev/developing_opendust/opendust/examples/ChainRotationBayesianOptimization
export OPENDUST_PYTHON="$(command -v python)"
./submit_updated_forces_batch_optimization.sh
```

The coordinator pins its workers to `CUDA_VISIBLE_DEVICES=0,1,2`, updates the
GP only after the complete batch, and resumes incomplete batches without
rerunning compatible evaluation artifacts.  Monitor with:

```bash
squeue -u "$USER"
tail -f slurm-<job_id>.out
tail -f results_updated_forces_batch/worker_logs/*.log
```

## Asynchronous constant-field three-GPU optimization

`async_constant_optimization_config.json` is the separate successor to the
synchronous quadratic-field search above.  It leaves all earlier result
directories untouched and writes to `results_async_constant_substeps_2p17_signed_radial/`.
The physical and optimization choices are:

- `131072 = 2^17` superions in every production stage;
- two BO coordinates only: `T_e` in `3--6 eV` and `n_0` in
  `2.5e13--2e15 m^-3` (logarithmic density coordinate);
- the radial target is the outward-positive projection of the measured normal
  force vector. In the updated table all eight targets point inward;
- all eight orbital force vectors are integrated on the ion substeps. Each
  main step uses both screened half-kicks, with the post-reinjection kick
  omitted for a replaced ion. The background is added once and the collection
  impulse remains separate. The field updates, BO score and its bootstrap
  uncertainty use these histories;
- fixed electron sticking probability `s_e = 1`;
- four constant-field stages per plasma point.  Stage 1 starts at Mach 0.5;
  after each stage the next field is
  `E = -(m_d g + mean(F_nonexternal,z)) / mean(Q)`, where both means include
  time and all eight dust particles.  The inlet Mach is recomputed from this
  field before preparing the next presheath;
- the GP observation is only `J_xy = (J_tangential + J_normal)/2`.  Vertical
  forces are still saved and plotted as a diagnostic but never enter the BO
  objective;
- 12 two-dimensional Sobol points followed by 60 noisy-GP proposals.

The coordinator maintains a live queue of three subprocesses pinned to GPUs
0, 1, and 2.  When any subprocess finishes, its result is incorporated and a
new point is launched on that GPU immediately.  Running points are included as
posterior-mean fantasies, preventing duplicate proposals without a synchronous
three-point barrier.  Checkpoints and `async_optimizer_state.json` allow the
same submission command to resume an interrupted run.

Submit or resume the one-week `rocky` allocation:

```bash
cd /home/avtimofeev/developing_opendust/opendust/examples/ChainRotationBayesianOptimization
export OPENDUST_PYTHON="$(command -v python)"
./submit_async_constant_optimization.sh
```

To start the signed-radial search from completed points in
`results_async_constant_substeps_2p17/`, use the following command in the same
environment and directory:

```bash
./submit_async_constant_optimization.sh --reuse-previous
```

For a source elsewhere, append its absolute path after `--reuse-previous`.
If the unsigned job is still running, keep its checkout and configuration
available to its workers and run this command from an updated separate checkout.
The import takes a one-time snapshot of completed evaluations. To include the
last workers' results, wait for them to finish before importing.

Before submitting the GPU job, the importer checks the experimental CSV hash,
stage settings and case identities. It copies each completed evaluation's
manifest and four stage JSON/NPZ pairs to the new run. It re-fits the radial
gradient and re-computes the horizontal objective and its bootstrap variance on
CPU. The new GP uses these observations. With 30 completed points, 42 new
evaluations remain in the 72-point budget. The import prints the counts and
writes completed indices and skipped directories to `imported_points.json`.
Resume that run with the ordinary submission command after the preceding job
exits. It is also possible to run just the import with
`python import_async_constant_points.py` before submitting.

Monitor the coordinator and individual workers with:

```bash
squeue -u "$USER"
tail -f slurm-<job_id>.out
tail -f results_async_constant_substeps_2p17_signed_radial/optimization.log
tail -f results_async_constant_substeps_2p17_signed_radial/worker_logs/*.log
```

### Continue with normalized force profiles

After the signed-radial job finishes, run the following from this example
directory in the cluster environment:

```bash
export OPENDUST_PYTHON="$(command -v python)"
./submit_async_constant_optimization.sh --profile
```

The job snapshots completed evaluations from
`results_async_constant_substeps_2p17_signed_radial/` when Slurm starts it.
For another source, append its absolute path after `--profile`. Use the same
command to resume after the job exits. The first import writes its source,
indices and skipped directories to
`results_async_profile_2p17_T2_n1e13/imported_points.json`. Resuming uses that
snapshot and the new run's checkpoints.

`async_profile_optimization_config.json` sets a total budget of 144 completed
points including imports. With 72 imported points, the GP chooses 72 more
over 2–6 eV and 1e13–2e15 m^-3 (log density). Two or more imported observations
initialize the GP directly. The physical model still uses four constant-field
stages, 131072 superions and substep forces.

Each component score is the squared norm of the eight force residuals divided
by the squared norm of that experimental profile. Fit one gradient G by least
squares to the signed radial targets using the corrected force F_r + Q G r.
Average the two component scores with equal weight. The same calculation runs
on 1000 joint moving-block resamples of force and charge, fitting G each time
and holding the experiment fixed. The GP receives the signed estimate
`objective = raw_horizontal_component - bootstrap_bias`, where
`bootstrap_bias = mean(resampled score) - raw_horizontal_component`, and the
sample variance of the resampled scores. The CSV and per-point JSON contain
these values. Negative estimates near zero are retained.

### Continue the profile search from 1 eV

Once the previous job has stopped, use the same cluster environment in this
directory:

```bash
export OPENDUST_PYTHON="$(command -v python)"
./submit_async_constant_optimization.sh --profile-1ev
```

This snapshots the completed four-stage evaluations in
`results_async_profile_2p17_T2_n1e13/`, including its imports from the two
earlier runs. An optional second argument selects another source directory.
The importer re-scores the saved force and charge histories, skips unfinished
points and writes the imported indices to
`results_async_profile_2p17_T1_n1e13/imported_points.json`.

The GP uses the expanded 1–6 eV and 1e13–2e15 m^-3 bounds. The preset
`async_profile_1ev_optimization_config.json` sets `count_imported_in_budget`
to false, so the budget is **72 additional completed points**. With 102
imports the target is 174. Resubmit the same command after a wall-time stop
to keep the original snapshot and use the remaining budget.

## Outputs

`results/evaluations/` holds per-point six-stage NPZ/JSON artifacts and force
tables. `evaluations.csv`, `optimizer_state.json`, and `optimization.log` are
updated after every point. `results/figures/` contains PNG/PDF optimizer maps,
force comparisons, radial-field decomposition, six-stage field/charge plots,
density/potential maps, and a Markdown summary of the best point.
