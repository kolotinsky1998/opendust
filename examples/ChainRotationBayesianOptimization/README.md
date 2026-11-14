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

## Outputs

`results/evaluations/` holds per-point six-stage NPZ/JSON artifacts and force
tables. `evaluations.csv`, `optimizer_state.json`, and `optimization.log` are
updated after every point. `results/figures/` contains PNG/PDF optimizer maps,
force comparisons, radial-field decomposition, six-stage field/charge plots,
density/potential maps, and a Markdown summary of the best point.
