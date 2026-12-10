"""Paired tangential ion-force estimators on the production integrator's kick grid."""

import csv
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from opendust_jax.models import COULOMB_CONSTANT


class MomentumBalance:
    names = ("endpoint", "direct", "balance", "conditional")

    def __init__(self, case, particle_id, radii_um):
        self.index = case["particle_ids"].index(particle_id)
        positions = np.array(case["simulation_positions_m"])
        center = positions[self.index]
        x, y, _ = case["laboratory_positions_m"][self.index]
        if np.hypot(x, y) == 0:
            raise ValueError("azimuthal direction undefined on the laboratory axis")
        self.tangent = jnp.array([-y, x, 0]) / np.hypot(x, y)
        self.radii = np.asarray(radii_um, dtype=float) * 1e-6
        grain_radius = case["dust"]["dust_diameter_m"] / 2
        sim = case["simulation"]
        clearance = min(
            np.linalg.norm(np.delete(positions, self.index, axis=0) - center, axis=1).min() - grain_radius,
            sim["radius_m"] - np.hypot(*center[:2]), sim["height_m"] / 2 - abs(center[2]),
        )
        if not np.all((self.radii > grain_radius) & (self.radii < clearance)):
            raise ValueError("each sphere must enclose only the target and lie inside the domain")
        self.chunks = []

    def segment(self, engine, dt, x0, v0, q0, v_collision, mean_jump, v_drift,
                drifted, v_arrival, invalid, x1, v1, q1, fast0, fast1, ownership):
        # All momenta and forces are projected onto the same laboratory tangent.
        m = engine.superion_mass_kg
        center = engine._dust_positions[self.index].astype(jnp.float64)
        radii = jnp.asarray(self.radii)[:, None]

        def project(vector):
            return vector.astype(jnp.float64) @ self.tangent

        def kick(points, charges, fast, active):
            delta = center - points
            r = jnp.linalg.norm(delta, axis=1)
            inside = r < radii
            inv = 1 / jnp.where(r > 0, r, 1.)
            coulomb = (COULOMB_CONSTANT * engine.superion_charge_C *
                       charges[self.index].astype(jnp.float64) * project(delta) * inv**3)
            u = r / engine.screening_length_m
            yukawa = coulomb * (1 + u) * jnp.exp(-u)
            regular = coulomb * (jnp.expm1(-u) + u * jnp.exp(-u))
            # fast includes the opposite Coulomb force on each ion.
            other = project(fast) + coulomb
            half_dt = 0.5 * dt.astype(jnp.float64)
            direct = half_dt * jnp.sum(jnp.where(active, yukawa, 0.))
            field = half_dt * jnp.sum(jnp.where(
                active, jnp.where(inside, regular + other, yukawa), 0.
            ), axis=1)
            return inside, direct, field

        old, direct0, field0 = kick(x0, q0, fast0, True)
        new, direct1, field1 = kick(x1, q1, fast1, ~invalid)
        arrived = jnp.linalg.norm(drifted - center, axis=1) < radii
        # Momentum transported during drift (including side reflection).
        flux = jnp.where(arrived, project(v_arrival), 0.) - jnp.where(old, project(v_drift), 0.)
        stored = jnp.where(new, project(v1), 0.) - jnp.where(old, project(v0), 0.)
        actual_jump = project(v_collision.astype(jnp.float64) - v0)
        transport = m * jnp.sum(flux - stored, axis=1)
        balance = field0 + field1 + transport + m * jnp.sum(old * actual_jump, axis=1)
        conditional = field0 + field1 + transport + m * jnp.sum(old * project(mean_jump), axis=1)
        collected = m * jnp.sum(ownership[:, self.index] * project(v_arrival))
        direct = jnp.broadcast_to(direct0 + direct1 + collected, balance.shape)
        return jnp.stack((direct, balance, conditional), axis=-1)

    def outer_step(self, engine, impulses, background, orbit, collection):
        bg = background[self.index].astype(jnp.float64) @ self.tangent
        integrated = impulses.sum(axis=0) / engine.simulation.dt_s + bg
        endpoint = (orbit[self.index] + collection[self.index]).astype(jnp.float64) @ self.tangent
        return jnp.column_stack((jnp.full(len(self.radii), endpoint), integrated))

    def record(self, chunk):
        self.chunks.append(chunk)

    def save(self, directory: Path, burn_in, block_sizes):
        force = np.concatenate(self.chunks)
        np.savez_compressed(directory / "momentum_history.npz", force_N=force,
                            steps=np.arange(1, len(force)+1), radii_m=self.radii,
                            methods=self.names, burn_in_step=burn_in, tangent=self.tangent)
        if not np.isfinite(force).all():
            raise ValueError("non-finite momentum history")
        force = force[burn_in-1:]
        closure = np.max(np.abs(force[:, :, 2] - force[:, :, 1]), axis=0)
        scale = np.max(np.abs(force[:, :, 1]), axis=0)
        rows = []
        for size in block_sizes:
            blocks = len(force) // size
            if blocks < 4:
                continue
            means = force[:blocks * size].reshape(blocks, size, len(self.radii), 4).mean(axis=1)
            # Resample matched blocks, preserving the covariance between methods.
            rng = np.random.default_rng(7551)
            draws = rng.integers(blocks, size=(2000, blocks))
            for r, radius in enumerate(self.radii):
                reference = means[:, r, 1]
                comparisons = [(name, means[:, r, j], reference, draws, 0, None)
                               for j, name in enumerate(self.names)]
                # Tune the coefficient on the first third. Drop a guard block and
                # evaluate on later blocks against their own matched direct series.
                pilot = blocks // 3
                if pilot >= 4:
                    noise = means[:, r, 3] - means[:, r, 2]
                    centered = noise[:pilot] - noise[:pilot].mean()
                    norm2 = centered @ centered
                    beta = -(centered @ (reference[:pilot] - reference[:pilot].mean())) / norm2 if norm2 else 0.
                    start = pilot + 1
                    held = reference[start:]
                    held_draws = rng.integers(len(held), size=(2000, len(held)))
                    comparisons.append(("fitted", held + beta * noise[start:], held,
                                        held_draws, start, beta))
                for method, sample, matched, indices, skipped, beta in comparisons:
                    diff = sample - matched
                    denominator = matched[indices].std(axis=1)
                    valid = denominator > 0
                    ratios = sample[indices[valid]].std(axis=1) / denominator[valid]
                    low, high = np.quantile(ratios, [.025, .975]) if ratios.size else (np.nan, np.nan)
                    rows.append(dict(radius_um=round(radius*1e6, 8), method=method, block_steps=size,
                                     blocks=len(sample), skipped_blocks=skipped, beta=beta, mean_N=sample.mean(), sem_N=sample.std(ddof=1)/np.sqrt(len(sample)),
                                     sem_ratio_to_direct=sample.std()/matched.std() if matched.std() else np.nan,
                                     ratio_ci_low=low, ratio_ci_high=high, paired_delta_N=diff.mean(),
                                     paired_delta_sem_N=diff.std(ddof=1)/np.sqrt(len(sample)),
                                     max_closure_error_N=closure[r]))
        if not rows:
            raise ValueError("need at least four complete blocks")
        with (directory / "momentum_comparison.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        # Integrator velocities/kicks use FP32. This is a numerical closure check.
        if np.any(closure > 2e-4 * scale + 1e-19):
            raise RuntimeError(f"momentum budget did not close: max residuals {closure} N")
