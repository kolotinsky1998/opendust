"""All-grain Yukawa impulse on the multirate integrator kick grid."""

import jax
import jax.numpy as jnp

from opendust_jax.models import COULOMB_CONSTANT


class SubstepOrbitForces:
    """Observe screened orbital forces only, one average per completed outer step."""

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
        return impulses.sum(axis=0) / engine.simulation.dt_s + background

    def record(self, chunk):
        self.chunks.append(chunk)
