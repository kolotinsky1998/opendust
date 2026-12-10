"""Integrate the screened ion impulse for every fixed grain on the kick grid."""

import csv

import jax
import jax.numpy as jnp
import numpy as np

from opendust_jax.models import COULOMB_CONSTANT


class ChainSubsteps:
    def __init__(self):
        self.chunks = []

    def segment(self, engine, dt, x0, v0, q0, v_collision, mean_jump, v_drift,
                drifted, v_arrival, invalid, x1, v1, q1, fast0, fast1, ownership):
        centers = engine._dust_positions.astype(jnp.float64)
        # Fold over grains so that temporary per-ion vectors need no grain axis.
        def screened_field(center, positions, active):
            delta = center - positions
            radius = jnp.linalg.norm(delta, axis=1)
            u = radius / engine.screening_length_m
            safe_radius = jnp.where(radius > 0, radius, 1.)
            weight = jnp.where(active, (1 + u) * jnp.exp(-u) / safe_radius**3, 0.)
            return jnp.sum(weight[:, None] * delta, axis=0)

        def impulse(grain):
            center, before, after = grain
            left = before * screened_field(center, x0, True)
            right = after * screened_field(center, x1, ~invalid)
            return (0.5 * dt.astype(jnp.float64) * COULOMB_CONSTANT
                    * engine.superion_charge_C) * (left + right)

        return jax.lax.map(impulse, (centers, q0, q1))

    def outer_step(self, engine, impulses, background, orbit, collection):
        return impulses.sum(axis=0) / engine.simulation.dt_s + background + collection

    def record(self, chunk):
        self.chunks.append(chunk)

    def save(self, directory, burn_in, block_sizes, result, ids, positions_lab, gravity):
        # Step zero is an initial condition. The first impulse covers step 1.
        substep = np.concatenate(self.chunks)
        endpoint = (result.dust_orbit_forces_N[1:].astype(float)
                    + result.dust_collection_forces_N[1:])
        other = result.dust_dust_forces_N[1:].astype(float) + result.dust_external_forces_N[1:]
        other[:, :, 2] += gravity
        if substep.shape != endpoint.shape or not np.isfinite(substep).all():
            raise ValueError("Invalid substep ion force history")

        np.savez_compressed(
            directory / "chain_substep_forces.npz", particle_ids=ids,
            steps=np.arange(1, len(substep) + 1), times_s=result.times_s[1:],
            laboratory_positions_m=positions_lab, burn_in_step=burn_in,
            substep_ion_N=substep, endpoint_ion_N=endpoint,
            substep_total_N=substep + other, endpoint_total_N=endpoint + other,
        )
        xy = positions_lab[:, :2]
        radius = np.linalg.norm(xy, axis=1, keepdims=True)
        radial = np.divide(xy, radius, out=np.full_like(xy, np.nan), where=radius > 0)
        tangent = np.column_stack((-radial[:, 1], radial[:, 0]))
        columns = ("particle_id", "force", "component", "block_steps", "blocks",
                   "substep_mean_N", "substep_sem_N", "endpoint_mean_N",
                   "endpoint_sem_N", "paired_delta_sem_N")
        with (directory / "chain_substep_summary.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            for name, first, second in (("ion", substep, endpoint),
                                        ("total", substep + other, endpoint + other)):
                pair = np.stack((first, second), axis=-1)[burn_in - 1:]
                for size in block_sizes:
                    blocks = len(pair) // size
                    means = pair[:blocks * size].reshape(blocks, size, *pair.shape[1:]).mean(axis=1)
                    for component, values in (
                        ("tangential", np.einsum("bpck,pc->bpk", means[:, :, :2], tangent)),
                        ("radial", np.einsum("bpck,pc->bpk", means[:, :, :2], radial)),
                        ("vertical", means[:, :, 2]),
                    ):
                        avg = values.mean(axis=0)
                        sem = values.std(axis=0, ddof=1) / np.sqrt(blocks)
                        paired = (values[..., 0] - values[..., 1]).std(axis=0, ddof=1) / np.sqrt(blocks)
                        for i, particle in enumerate(ids):
                            writer.writerow((particle, name, component, size, blocks, avg[i, 0],
                                             sem[i, 0], avg[i, 1], sem[i, 1], paired[i]))
