"""Run exactly one manifest row. Only --smoke permits a tiny CPU simulation."""
import argparse
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import os
import sys
import time

from common import HERE, REF, E, digest, geometry, save, complete, pilot, case

sys.path.insert(0, str(HERE.parents[1] / "src"))
import numpy as np
import jax
import jax.numpy as jnp
from jax.experimental import io_callback
import opendust_jax as od
from opendust_jax.substep_forces import SubstepOrbitForces

jax.config.update("jax_enable_x64", True)


class SamplingEngine(od.OpenDustJAX):
    """Stream synchronized maps without retaining the full ion trajectory."""

    def setup_maps(self, start, interval, smoke):
        self.samples = []
        self.start, self.interval = start, interval

        def axis(limit, n):
            u = np.linspace(-1.0, 1.0, n)
            return jnp.asarray(limit * np.sinh(3 * u) / np.sinh(3.0), jnp.float32)

        self.x = axis(self.simulation.radius_m, 11 if smoke else 97)
        self.z = axis(self.simulation.height_m / 2, 17 if smoke else 193)
        xx, zz = jnp.meshgrid(self.x, self.z)
        targets = jnp.stack((xx.ravel(), jnp.zeros(xx.size, jnp.float32), zz.ravel()), axis=1)
        self.compensation = self.background.potential_and_gradient(targets)[0].reshape(xx.shape)

    def _fast_force(self, positions, charges):
        if not self.dust_particles:
            # No zero-size dust operands into the optional CUDA FFI.
            return (
                jnp.zeros_like(positions)
                .at[:, 2]
                .set(self.superion_charge_C * self._axial_electric_field_V_m(positions[:, 2]))
            )
        return super()._fast_force(positions, charges)

    def _orbit_force(self, positions, charges):
        if not self.dust_particles:
            return jnp.empty((0, 3), dtype=positions.dtype)
        return super()._orbit_force(positions, charges)

    def _record(self, step, values):
        self.samples.append((int(step), np.array(values, copy=True)))

    def _step_multirate(self, carry, unused, *, observer=None):
        carry, history = super()._step_multirate(carry, unused, observer=observer)
        if hasattr(self, "samples"):
            s = carry.state.step

            def sample():
                planes = [
                    od.plane_potential_snapshot_V(
                        carry.state.positions_m,
                        self.x,
                        self.z,
                        self.superion_charge_C,
                        self.screening_length_m,
                        self.softening_m,
                        self._background_coefficients,
                        plane=plane,
                        source_block_size=min(4096, self.simulation.particle_count),
                    )
                    + self.compensation
                    for plane in ("xz", "yz")
                ]
                io_callback(self._record, None, s, jnp.stack(planes), ordered=True)

            jax.lax.cond(
                (s >= self.start) & ((s - self.start) % self.interval == 0), sample, lambda: None
            )
        return carry, history


def simulate(job, folder, smoke):
    started = time.monotonic()
    if job["reference"] != digest(REF):
        raise ValueError("different plasma reference")
    if not smoke and (
        jax.default_backend() != "gpu"
        or len(jax.devices()) != 1
        or not od.cuda_pair_forces_available()
    ):
        raise RuntimeError("one visible GPU and the OpenDust CUDA library required")
    R, H, count, grains = geometry(job)
    refine = job["refine"]
    steps, burn = REF["steps"] * refine, REF["burn_in_step"] * refine
    stride = REF["diagnostic_interval"] * refine
    dt = REF["dt_s"] / refine
    background_config = REF["background"].copy()
    if smoke:
        steps, burn, stride, count = 32, 8, 2, 128
        background_config.update(
            grid_spacing_screening_lengths=0.5,
            consecutive_blocks=1,
            minimum_transit_times=0.1,
            block_transit_times=0.15,
            averaging_blocks=1,
            minimum_samples_per_convergence_window=2,
            density_tolerance=100.0,
            flux_tolerance=100.0,
        )
    plasma = od.ArgonPresheathPlasmaSI(
        **{
            k: REF[k]
            for k in (
                "neutral_temperature_K",
                "electron_temperature_K",
                "reference_density_m3",
                "pressure_Pa",
                "ion_mass_kg",
            )
        },
        inlet_mach=REF["mach"],
        electric_field=od.QuadraticElectricFieldSI(**REF["field"])
    )
    collision = od.ArgonNullCollisionModel(
        plasma, maximum_relative_speed_m_s=od.presheath_preparation_speed_limit_m_s(plasma)
    )
    cfg = dict(
        radius_m=R,
        height_m=H,
        particle_count=count,
        force_backend="jax" if smoke else "cuda",
        step_chunk_size=8 if smoke else 163,
        collision_subcycling=od.CollisionSubcyclingConfig(
            substeps=REF["resolved_collision_substeps"]
        ),
    )
    # Match the preparation in each fixed-charge/control group, but vary production seeds.
    prep_seed = (
        139000 + job["repeat"] if job["kind"] in ("fixed", "control") else job["seed"] ^ 0x129A7
    )
    preparation = od.SimulationConfigSI(steps=0, dt_s=REF["dt_s"], seed=prep_seed, **cfg)
    print("preparing", job, jax.devices(), flush=True)
    shared = job.get("target_background")
    if shared and job["scale"] == 1:
        from target import config, sha
        from opendust_jax.presheath import load_presheath_background

        base = folder.parents[1]
        path = base / "shared_background.npz"
        cfg_target = config(base)
        if (
            smoke
            or cfg_target["background"] != shared
            or sha(path) != cfg_target["background_sha256"]
        ):
            raise ValueError("inconsistent shared background")
        background = load_presheath_background(path)
        if background.fingerprint != shared:
            raise ValueError("wrong background fingerprint")
        prep_seed = None
    else:
        background = od.prepare_presheath_background(
            plasma,
            preparation,
            od.PresheathEquilibrationConfig(
                output_prefix=folder / "presheath",
                source_block_size=min(4096, count),
                **background_config
            ),
            collision_model=collision,
        )
    jax.block_until_ready(background.potential_V)
    prepared = time.monotonic()
    dust = [
        od.DustParticleSI(
            position_m=at,
            radius_m=REF["dust_diameter_m"] / 2,
            initial_charge_C=(q if q is not None else -4300.0) * E,
            charge_mode="self_consistent" if q is None else "fixed",
            electron_sticking_probability=REF["electron_sticking_probability"],
        )
        for at, q in grains
    ]
    production = od.SimulationConfigSI(
        steps=steps,
        dt_s=dt,
        seed=job["seed"],
        **cfg,
        charging_subcycling=od.ChargingSubcyclingConfig(substeps=REF["resolved_charging_substeps"])
    )
    engine = SamplingEngine(
        plasma, production, dust, background=background, collision_model=collision
    )
    maps = job["kind"] in ("control", "fixed")
    if maps:
        engine.setup_maps(burn, stride, smoke)
    # Pair jobs measure charge only. The observer does not feed the dynamics.
    charge_only = bool(shared and job["kind"] in ("pair", "solo"))
    obs = SubstepOrbitForces() if dust and not charge_only else None
    print("production", steps, "steps,", engine.integration_segments, "segments", flush=True)
    out = engine.run(multirate_observer=obs)
    jax.block_until_ready(out.final_state.positions_m)
    jax.effects_barrier()
    orbit = out.dust_orbit_forces_N
    if obs:
        orbit = np.concatenate([orbit[:1], *obs.chunks])
    arrays = dict(
        time_s=out.times_s,
        charge_C=out.dust_charges_C,
        orbit_N=orbit,
        collection_N=out.dust_collection_forces_N,
        direct_N=out.dust_dust_forces_N,
        external_N=out.dust_external_forces_N,
    )
    if maps:
        indices, planes = zip(*engine.samples)
        np.testing.assert_array_equal(indices, np.arange(burn, steps + 1, stride))
        arrays.update(
            sample_step=np.array(indices),
            x_m=np.asarray(engine.x),
            z_m=np.asarray(engine.z),
            potential_V=np.stack(planes),
            compensation_V=np.asarray(engine.compensation),
        )
    if orbit.shape != (steps + 1, len(grains), 3) or not all(
        np.isfinite(a).all() for a in arrays.values()
    ):
        raise RuntimeError("invalid output history")
    for i, (_, q) in enumerate(grains):
        if q is not None:
            np.testing.assert_allclose(arrays["charge_C"][:, i] / E, q, rtol=2e-6)
    tmp = folder / "partial.npz"
    np.savez_compressed(tmp, **arrays)
    data = folder / "raw.npz"
    tmp.replace(data)
    meta = dict(
        job=job,
        reference=REF,
        smoke=smoke,
        steps=steps,
        burn=burn,
        dt_s=dt,
        weight=engine.superion_weight,
        count=count,
        radius_m=R,
        height_m=H,
        dust=[asdict(d) for d in dust],
        prep_seed=prep_seed,
        background=background.fingerprint,
        charge_only=charge_only,
        collisions=engine.collision_substeps,
        charging=engine.charging_substeps,
        segments=engine.integration_segments,
        jax=jax.__version__,
        device=str(jax.devices()[0]),
        prep_s=prepared - started,
        elapsed_s=time.monotonic() - started,
        slurm_id=os.getenv("SLURM_JOB_ID"),
        revision=os.getenv("OD_REVISION"),
        bytes=data.stat().st_size,
        sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
    )
    save(folder / "done.json", meta)
    print("completed", folder, meta["elapsed_s"], "s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        jobs = pilot() + [case("pair", q=-4310.0, z=0.00035)]
        args.root = args.root / "smoke_only"
    else:
        if not args.manifest:
            parser.error("production requires --manifest")
        jobs = json.loads(args.manifest.read_text())
    job = jobs[args.index]
    if not complete(args.root, job, smoke=args.smoke):
        folder = args.root / "runs" / job["id"]
        folder.mkdir(exist_ok=True, parents=True)
        simulate(job, folder, args.smoke)
