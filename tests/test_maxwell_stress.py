import jax.numpy as jnp
import numpy as np

from opendust_jax import (
    DustParticleSI,
    MaxwellianPlasmaSI,
    MaxwellStressConfig,
    OpenDustJAX,
    PolynomialBackgroundConfig,
    SimulationConfigSI,
)
from opendust_jax.maxwell_stress import integrate_maxwell_spheres
from opendust_jax.models import COULOMB_CONSTANT, ELEMENTARY_CHARGE_C


def test_maxwell_sphere_recovers_coulomb_force_in_uniform_field():
    charge = -1.2e-15
    electric_field = np.array([11., -24., 72.])
    offsets = np.linspace(-115e-6, 115e-6, 11)
    xyz = np.stack(np.meshgrid(offsets, offsets, offsets, indexing="ij"), axis=-1)
    potential = -xyz @ electric_field
    radii = np.array([60e-6, 100e-6])
    actual, _ = integrate_maxwell_spheres(
        offsets, potential, potential * charge / ELEMENTARY_CHARGE_C,
        np.zeros_like(potential), charge, np.zeros(3), np.zeros((2, 3)),
        radii, 200e-6, 12,
    )
    np.testing.assert_allclose(
        actual, np.broadcast_to(charge * electric_field, (2, 3)), rtol=1e-8,
    )


def test_screened_stress_recovers_yukawa_force_inside_and_outside_sphere():
    charge = -1.1e-15
    ion_charge = 2.0e-17
    length = 200e-6
    radii = np.array([60e-6, 115e-6])
    offsets = np.linspace(-135e-6, 135e-6, 31)
    nodes = np.stack(np.meshgrid(offsets, offsets, offsets, indexing="ij"), axis=-1)
    # This source lies outside the first sphere and inside the second.
    source = np.array([86., 8., -3.]) * 1e-6
    distance = np.linalg.norm(nodes - source, axis=-1)
    potential = COULOMB_CONSTANT * ion_charge * np.exp(-distance / length) / distance
    center_distance = np.linalg.norm(source)
    ratio = center_distance / length
    direct = (
        -COULOMB_CONSTANT * ion_charge * charge
        * np.exp(-ratio) * (1 + ratio) * source / center_distance**3
    )
    _, screened = integrate_maxwell_spheres(
        offsets, potential, potential * charge / ELEMENTARY_CHARGE_C,
        np.zeros_like(potential), charge, np.zeros(3), np.array([np.zeros(3), direct]),
        radii, length, 44,
    )
    error = np.linalg.norm(screened - direct, axis=1)
    assert np.all(error < 0.025 * np.linalg.norm(direct))


def test_maxwell_schedule_leaves_ion_trajectory_and_direct_forces_unchanged():
    plasma = MaxwellianPlasmaSI(300, 30_000, 1e14, 0.3, 6.63352e-26)
    simulation = SimulationConfigSI(
        radius_m=0.003, height_m=0.006, particle_count=20,
        dt_s=1e-9, steps=11, seed=2, step_chunk_size=4, force_backend="jax",
    )
    dust = [DustParticleSI((0, 0, 0), 2.5e-6, -1e-15, charge_mode="fixed")]
    options = {"background": PolynomialBackgroundConfig(enabled=False)}
    plain = OpenDustJAX(plasma, simulation, dust, **options)
    stress = OpenDustJAX(
        plasma, simulation, dust, **options,
        maxwell_stress=MaxwellStressConfig(
            radii_m=(100e-6, 200e-6), start_step=3, interval=2,
            grid_points=7, quadrature_order=8, samples_per_block=2,
        ),
    )
    initial = plain.initial_state()._replace(step=jnp.asarray(4, dtype=jnp.int32))
    expected = plain.run(initial)
    actual = stress.run(initial)
    np.testing.assert_array_equal(actual.final_state.positions_m, expected.final_state.positions_m)
    np.testing.assert_allclose(
        actual.dust_orbit_forces_N, expected.dust_orbit_forces_N, rtol=1e-6, atol=5e-20,
    )
    diagnostic = actual.maxwell_stress
    assert diagnostic is not None
    np.testing.assert_array_equal(diagnostic.sample_steps, [5, 7, 9, 11, 13, 15])
    np.testing.assert_array_equal(diagnostic.block_sample_counts, [2, 2, 2])
    np.testing.assert_allclose(
        diagnostic.block_direct_force_N, actual.dust_orbit_forces_N[
            diagnostic.sample_steps - 4
        ].astype(float).reshape(3, 2, 1, 3).mean(axis=1), rtol=1e-12, atol=0,
    )
    assert diagnostic.mean_maxwell_force_N.shape == (1, 2, 3)
    assert np.isfinite(diagnostic.coarse_grid_force_delta_N).all()
