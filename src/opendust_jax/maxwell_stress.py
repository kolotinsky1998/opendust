"""Local potential sampling and post-run Maxwell stress on dust-centered spheres."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from opendust_jax.grid_potential import blocked_yukawa_sum
from opendust_jax.models import (
    COULOMB_CONSTANT,
    ELEMENTARY_CHARGE_C,
    EPSILON_0_F_M,
    MaxwellStressConfig,
)


class MaxwellSums(NamedTuple):
    counts: jax.Array
    potential_V: jax.Array
    charge_weighted_potential_V: jax.Array
    near_force_N: jax.Array


@dataclass(frozen=True)
class MaxwellStressResult:
    radii_m: np.ndarray
    grid_offsets_m: np.ndarray
    sample_steps: np.ndarray
    block_sample_counts: np.ndarray
    block_mean_charge_C: np.ndarray
    block_ion_potential_V: np.ndarray
    block_charge_weighted_ion_potential_V: np.ndarray
    block_near_force_N: np.ndarray
    background_potential_V: np.ndarray
    background_field_V_m: np.ndarray
    mean_maxwell_force_N: np.ndarray
    mean_screened_force_N: np.ndarray
    block_maxwell_force_N: np.ndarray
    block_screened_force_N: np.ndarray
    block_direct_force_N: np.ndarray
    coarse_grid_force_delta_N: np.ndarray
    refined_quadrature_force_delta_N: np.ndarray


def sample_maxwell_potential(
    sums: MaxwellSums,
    positions_m: jax.Array,
    charges_C: jax.Array,
    dust_positions_m: jax.Array,
    targets_m: jax.Array,
    radii_m: jax.Array,
    screening_length_m: float,
    ion_charge_C: float,
    softening_m: float,
    samples_per_block: int,
) -> MaxwellSums:
    block = jnp.sum(sums.counts) // samples_per_block
    values = (COULOMB_CONSTANT * ion_charge_C) * blocked_yukawa_sum(
        positions_m, targets_m, screening_length_m, softening_m,
        source_block_size=min(4096, positions_m.shape[0]),
    )
    potential = values.reshape(sums.potential_V.shape[1:])

    # For the screened stress identity subtract the reaction on sources
    # inside the sphere, equivalently add their direct force on the dust.
    delta = dust_positions_m[:, None, :] - positions_m[None, :, :]
    distance = jnp.linalg.norm(delta, axis=-1)
    safe_r = jnp.where(distance > 0, distance, 1.0)
    ratio = safe_r / screening_length_m
    kernel = jnp.where(distance > 0, jnp.exp(-ratio) * (1 + ratio) / safe_r**3, 0)
    forces = (COULOMB_CONSTANT * ion_charge_C) * (
        charges_C[:, None] * kernel
    )[..., None] * delta
    interior = distance[:, None, :] < radii_m[None, :, None]
    near = jnp.einsum(
        "drn,dnc->drc", interior.astype(forces.dtype), forces,
        precision=jax.lax.Precision.HIGHEST,
    )
    return MaxwellSums(
        sums.counts.at[block].add(1),
        sums.potential_V.at[block].add(potential),
        sums.charge_weighted_potential_V.at[block].add(
            (charges_C / ELEMENTARY_CHARGE_C)[:, None, None, None] * potential
        ),
        sums.near_force_N.at[block].add(near),
    )


def sphere_quadrature(order: int) -> tuple[np.ndarray, np.ndarray]:
    cos_theta, polar_weights = np.polynomial.legendre.leggauss(order)
    azimuth = np.pi / order * np.arange(2 * order)
    sin_theta = np.sqrt(1 - cos_theta**2)
    normals = np.stack(np.broadcast_arrays(
        sin_theta[:, None] * np.cos(azimuth),
        sin_theta[:, None] * np.sin(azimuth),
        cos_theta[:, None],
    ), axis=-1).reshape(-1, 3)
    return normals, np.repeat(polar_weights / (4 * order), 2 * order)


def integrate_maxwell_spheres(
    offsets_m: np.ndarray,
    ion_potential_V: np.ndarray,
    charge_weighted_potential_V: np.ndarray,
    background_potential_V: np.ndarray,
    charge_C: float,
    background_field_V_m: np.ndarray,
    near_force_N: np.ndarray,
    radii_m: np.ndarray,
    screening_length_m: float,
    quadrature_order: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ordinary Maxwell and screened stress forces for one dust grain.

    The charge-weighted potential is averaged with multiplier Q/e before
    interpolation. For the screened identity it contains only in-domain ions.
    """
    scale = offsets_m[-1]
    axes = (offsets_m / scale,) * 3
    values = np.stack((
        ion_potential_V + background_potential_V, charge_weighted_potential_V,
    ), axis=-1)
    spline = RegularGridInterpolator(
        axes, values, method="cubic", solver_args={"rtol": 1e-10, "atol": 1e-12},
    )
    normals, weights = sphere_quadrature(quadrature_order)
    nodes = (radii_m[:, None, None] / scale) * normals[None, :, :]
    field = -np.stack([
        spline(nodes, nu=tuple(1 if k == axis else 0 for k in range(3)))
        for axis in range(3)
    ], axis=-1) / scale

    ion_field = field[:, :, 0]
    normal_component = np.einsum("rnc,nc->rn", ion_field, normals)
    field_squared = np.einsum("rnc,rnc->rn", ion_field, ion_field)
    ion_traction = (
        ion_field * normal_component[..., None]
        - 0.5 * field_squared[..., None] * normals
    )
    area = 4 * np.pi * radii_m**2
    # The Coulomb self-field's cross traction is Q times the mean ion field.
    # The purely radial self stress integrates to zero.
    maxwell = charge_C * np.einsum("n,rnc->rc", weights, ion_field)
    maxwell += (EPSILON_0_F_M * area[:, None]) * np.einsum(
        "n,rnc->rc", weights, ion_traction
    )

    ratio = radii_m / screening_length_m
    screened = ELEMENTARY_CHARGE_C * (np.exp(-ratio) * (1 + ratio))[:, None]
    screened = screened * np.einsum("n,rnc->rc", weights, field[:, :, 1])
    screened -= (ELEMENTARY_CHARGE_C * np.exp(-ratio) * radii_m
                 / screening_length_m**2)[:, None] * np.einsum(
        "n,rn,nc->rc", weights, spline(nodes)[:, :, 1], normals
    )
    screened += near_force_N + charge_C * background_field_V_m[None, :]
    return maxwell, screened


def finish_maxwell_stress(
    config: MaxwellStressConfig,
    offsets_m: np.ndarray,
    sample_steps: np.ndarray,
    sums: MaxwellSums,
    background_potential_V: np.ndarray,
    background_field_V_m: np.ndarray,
    sampled_charges_C: np.ndarray,
    sampled_orbit_N: np.ndarray,
    screening_length_m: float,
) -> MaxwellStressResult:
    counts = np.asarray(sums.counts)
    radii = np.asarray(config.radii_m)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    charge = np.add.reduceat(sampled_charges_C.astype(float), starts, axis=0) / counts[:, None]
    direct = np.add.reduceat(sampled_orbit_N.astype(float), starts, axis=0) / counts[:, None, None]
    norm = counts[:, None, None, None, None]
    potential = np.asarray(sums.potential_V) / norm
    weighted = np.asarray(sums.charge_weighted_potential_V) / norm
    near = np.asarray(sums.near_force_N) / counts[:, None, None, None]

    if not np.isfinite(potential).all() or not np.isfinite(weighted).all():
        raise RuntimeError(
            "Non-finite Maxwell potential grid. Use a positive potential softening "
            "if a macroion coincides with a grid node."
        )

    def integrate(potential, weighted, charge, near, *, grid_stride=1, order=None):
        mesh = np.s_[::grid_stride, ::grid_stride, ::grid_stride]
        pair = [
            integrate_maxwell_spheres(
                offsets_m[::grid_stride], v[mesh], w[mesh], bg[mesh],
                q, field, f, radii, screening_length_m,
                config.quadrature_order if order is None else order,
            )
            for v, w, bg, q, field, f in zip(
                potential, weighted, background_potential_V, charge,
                background_field_V_m, near, strict=True,
            )
        ]
        return np.moveaxis(np.asarray(pair), 1, 0)

    # The full Maxwell tensor is nonlinear. Use the potential averaged over
    # the entire run for the headline estimate, and each block for its scatter.
    mean_inputs = [
        np.average(value, axis=0, weights=counts)
        for value in (potential, weighted, charge, near)
    ]
    means = integrate(*mean_inputs)
    coarse_delta = integrate(*mean_inputs, grid_stride=2) - means
    quadrature_delta = integrate(*mean_inputs, order=2 * config.quadrature_order) - means
    blocks = np.asarray([integrate(*values) for values in zip(
        potential, weighted, charge, near, strict=True,
    )])
    return MaxwellStressResult(
        radii_m=radii,
        grid_offsets_m=offsets_m,
        sample_steps=sample_steps,
        block_sample_counts=counts,
        block_mean_charge_C=charge,
        block_ion_potential_V=potential,
        block_charge_weighted_ion_potential_V=weighted,
        block_near_force_N=near,
        background_potential_V=background_potential_V,
        background_field_V_m=background_field_V_m,
        mean_maxwell_force_N=means[0],
        mean_screened_force_N=means[1],
        block_maxwell_force_N=blocks[:, 0],
        block_screened_force_N=blocks[:, 1],
        block_direct_force_N=direct,
        coarse_grid_force_delta_N=coarse_delta,
        refined_quadrature_force_delta_N=quadrature_delta,
    )
