"""Exercise sphere crossings and collection even when a small smoke run has no hits."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from examples.ChainRotationMaxwellStress.momentum_balance import MomentumBalance
from opendust_jax.models import COULOMB_CONSTANT


def test_discrete_impulses_for_crossings_collection_and_collision():
    with jax.enable_x64():
        case = dict(particle_ids=[1, 2], laboratory_positions_m=[[1, 0, 0], [2, 0, 0]],
                    simulation_positions_m=[[0, 0, 0], [0, 0, 6]],
                    dust=dict(dust_diameter_m=0.2), simulation=dict(radius_m=10, height_m=20))
        obs = MomentumBalance(case, 1, [1.e6, 2.e6])
        engine = SimpleNamespace(_dust_positions=jnp.array(case["simulation_positions_m"]),
                                 superion_mass_kg=2., superion_charge_C=1./COULOMB_CONSTANT,
                                 screening_length_m=3.)
        dt = jnp.array(1.)
        charge = jnp.array([-0.01, 0.])
        # First ion enters both spheres, second leaves, third is collected.
        x = jnp.array([[0., 2.1, 0.], [0., .9, 0.], [0., .6, 0.]])
        v = jnp.array([[0., -1.4, 0.], [0., 1.3, 0.], [0., -.55, 0.]])
        def fast_force(pos):
            coulomb = charge[0] * pos / jnp.linalg.norm(pos, axis=1)[:, None]**3
            return coulomb + jnp.array([0., .02, 0.])

        fast0 = fast_force(x)
        jump = jnp.array([[0., .1, 0.], [0., -.1, 0.], [0., 0., 0.]])
        expected_jump = jump * 0.3
        half = v + jump + .25 * fast0
        arrived = x + half
        invalid = jnp.array([False, False, True])
        assert jnp.linalg.norm(arrived[-1]) < .1
        injected = jnp.where(invalid[:, None], jnp.array([0., 5., 0.]), arrived)
        fast1 = fast_force(injected)
        final = jnp.where(invalid[:, None], 0., half + .25 * fast1)
        ownership = jnp.array([[0, 0], [0, 0], [1, 0]])
        direct, balance, conditional = np.asarray(obs.segment(
            engine, dt, x, v, charge, v+jump, expected_jump, half, arrived, half,
            invalid, injected, final, charge, fast0, fast1, ownership,
        )).T
        np.testing.assert_allclose(balance, direct, atol=1e-13)
        # Only the second and third ions were inside at the instant of collision.
        np.testing.assert_allclose(conditional - direct, 2.*.07, atol=1e-13)


def test_conditional_jump_matches_sampled_argon_operator():
    import json
    from pathlib import Path

    from opendust_jax import (
        ArgonNullCollisionModel, ArgonPresheathPlasmaSI, QuadraticElectricFieldSI,
        presheath_preparation_speed_limit_m_s,
    )

    plasma_params = json.loads(Path(__file__).with_name("evaluation_027.json").read_text())["plasma"]
    plasma_params["electric_field"] = QuadraticElectricFieldSI(**plasma_params["electric_field"])
    plasma = ArgonPresheathPlasmaSI(**plasma_params)
    model = ArgonNullCollisionModel(
        plasma, maximum_relative_speed_m_s=presheath_preparation_speed_limit_m_s(plasma)
    )
    key = jax.random.PRNGKey(435)
    v = jnp.tile(jnp.array([[900., 150., 0.]], dtype=jnp.float32), (65536, 1))
    args = (key, v, plasma.ion_thermal_speed_m_s, .09/model.maximum_frequency_s)
    actual, events, expected = model.apply_with_conditional_impulse(*args)
    original, _ = model.apply(*args)
    np.testing.assert_array_equal(actual, original)
    assert np.asarray(events.charge_exchange).any() and np.asarray(events.elastic).any()
    residual = np.asarray(actual - v - expected, dtype=float)
    assert np.all(np.abs(residual.mean(axis=0)) < 5 * residual.std(axis=0) / np.sqrt(len(v)))
