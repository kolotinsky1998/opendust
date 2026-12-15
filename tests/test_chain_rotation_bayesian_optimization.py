import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import jax.numpy as jnp

from opendust_jax.physics import update_dust_charges_C
from opendust_jax import (
    ExponentialElectricFieldSI,
    axial_electric_field_values_V_m,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_DIR = REPO_ROOT / "examples" / "ChainRotationBayesianOptimization"


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, EXAMPLE_DIR / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


if str(EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_DIR))
bo = load_module("chain_rotation_bo_statistics", "bayesian_optimization.py")
simulation = load_module("chain_rotation_bo_simulation", "simulation.py")
local_runner = load_module(
    "chain_rotation_local_exponential", "run_local_exponential_optimization.py"
)
batch_runner = load_module(
    "chain_rotation_batch_quadratic", "run_batch_quadratic_optimization.py"
)
async_constant_runner = load_module(
    "chain_rotation_async_constant", "run_async_constant_optimization.py"
)


def config():
    return simulation.load_config(EXAMPLE_DIR / "optimization_config.json")


def initial_case(value=None):
    value = config() if value is None else value
    return simulation.evaluation_case(
        value, 0, value.initial_temperature_eV, value.initial_density_m3
    )


def test_configuration_has_requested_two_iteration_levels_and_fixed_particle_count():
    value = config()
    assert value.inner_iterations == 6
    assert value.max_evaluations == 64
    assert value.particle_count == 2**17
    assert value.temperature_bounds_eV == (3.0, 6.0)
    assert value.density_bounds_m3 == (5.0e13, 2.0e15)
    assert value.initial_temperature_eV == 5.0
    assert value.initial_density_m3 == 1.0e14


def test_vertical_configuration_extends_legacy_workflow_without_changing_it():
    legacy = config()
    vertical = simulation.load_config(EXAMPLE_DIR / "vertical_optimization_config.json")
    assert not legacy.vertical_mode
    assert legacy.inner_iterations == 6
    assert vertical.vertical_mode
    assert vertical.minimum_inner_iterations == 6
    assert vertical.inner_iterations == 12
    assert vertical.electron_sticking_bounds == (0.2, 1.0)
    assert vertical.initial_electron_sticking_probability == 1.0
    assert vertical.slurm_wall_time_s == 604800.0
    case = simulation.evaluation_case(vertical, 0, 5.0, 1.0e14)
    assert case.electron_sticking_probability == 1.0
    assert case.name.endswith("_se_1")


def test_updated_force_batch_configuration_and_sobol_design():
    value = simulation.load_config(
        EXAMPLE_DIR / "updated_forces_batch_optimization_config.json"
    )
    assert value.batch_mode
    assert value.batch_size == 3
    assert value.max_evaluations == 72
    assert value.sobol_initial_points == 12
    assert value.gp_evaluations == 60
    assert value.temperature_bounds_eV == (3.0, 6.0)
    assert value.density_bounds_m3 == (5.0e13, 2.0e15)
    assert value.electron_sticking_bounds == (0.2, 1.0)
    assert value.quadratic_vertex_region == "downstream"
    assert value.combined_physical_vertical_objective
    assert value.dust_diameter_m == pytest.approx(5.17e-6)
    assert value.dust_radius_m == pytest.approx(2.585e-6)
    assert value.dust_mass_kg == pytest.approx(1.078093729345213e-13)
    assert value.dust_mass_kg * value.gravity_m_s2 == pytest.approx(
        1.057609948487654e-12
    )
    experiment = bo.load_experimental_forces(value.experimental_force_csv)
    assert experiment.tangential_force_N[0] == pytest.approx(
        1.7227502308896387e-15
    )
    assert experiment.normal_force_N[0] == pytest.approx(3.720587714210854e-15)
    raw = {
        "sobol_initial_points": value.sobol_initial_points,
        "base_seed": value.base_seed,
        "temperature_bounds_eV": value.temperature_bounds_eV,
        "density_bounds_m3": value.density_bounds_m3,
        "electron_sticking_bounds": value.electron_sticking_bounds,
    }
    design = batch_runner.sobol_initial_design(raw)
    assert len(design) == 12
    assert len(set(design)) == 12
    assert all(3.0 <= row[0] <= 6.0 for row in design)
    assert all(5.0e13 <= row[1] <= 2.0e15 for row in design)
    assert all(0.2 <= row[2] <= 1.0 for row in design)


def test_async_constant_configuration_is_two_dimensional_and_fixed_sticking():
    value = simulation.load_config(
        EXAMPLE_DIR / "async_constant_optimization_config.json"
    )
    assert value.field_model == "constant"
    assert value.inner_iterations == value.minimum_inner_iterations == 4
    assert value.particle_count == 2**17
    assert value.project_normal_xy
    experiment = bo.load_experimental_forces(value.experimental_force_csv, project_normal_xy=True)
    np.testing.assert_allclose(experiment.normal_force_N * 1e15,
                               [-3.721, -16.636, -35.565, -40.133, -43.569, -40.804, -35.910, -25.581],
                               atol=0.001)
    assert value.substep_orbit_forces
    assert value.density_bounds_m3 == (2.5e13, 2.0e15)
    assert value.horizontal_objective_only
    assert value.electron_sticking_bounds == (1.0, 1.0)
    assert value.initial_electron_sticking_probability == 1.0
    assert value.batch_size == 3
    assert value.sobol_initial_points == 12
    assert value.gp_evaluations == 60
    raw = {
        "sobol_initial_points": value.sobol_initial_points,
        "base_seed": value.base_seed,
        "temperature_bounds_eV": value.temperature_bounds_eV,
        "density_bounds_m3": value.density_bounds_m3,
    }
    design = async_constant_runner.sobol_initial_design(raw)
    assert len(design) == 12
    assert len(set(design)) == 12
    assert all(len(point) == 2 for point in design)
    case = simulation.evaluation_case(value, 0, 5.0, 1.0e14)
    assert case.electron_sticking_probability == 1.0


def test_one_ev_continuation_keeps_physics_and_adds_to_imported_budget():
    old = simulation.load_config(EXAMPLE_DIR / "async_profile_optimization_config.json")
    new = simulation.load_config(EXAMPLE_DIR / "async_profile_1ev_optimization_config.json")
    assert new.temperature_bounds_eV == (1.0, 6.0)
    assert new.density_bounds_m3 == old.density_bounds_m3
    assert new.output_dir != old.output_dir
    assert new.normalized_profile_objective and new.project_normal_xy
    assert new.particle_count == old.particle_count == 2**17
    assert new.substep_orbit_forces and new.inner_iterations == 4
    assert new.evaluation_limit(102) == 174
    assert new.evaluation_limit(144) == 216
    assert old.evaluation_limit(102) == 144
    assert "count_imported_in_budget" not in simulation.config_payload(old)


def test_profile_objective_refits_gradient_and_retains_negative_bias_correction():
    preset = simulation.load_config(EXAMPLE_DIR / "async_profile_optimization_config.json")
    assert preset.normalized_profile_objective and preset.project_normal_xy
    assert preset.temperature_bounds_eV == (2.0, 6.0)
    assert preset.density_bounds_m3 == (1e13, 2e15)
    experiment = bo.load_experimental_forces(preset.experimental_force_csv, project_normal_xy=True)
    rng = np.random.default_rng(418)
    charge = rng.normal(-1e-15, 4e-17, size=(160, 8))
    gradient = 4e5
    radial = experiment.normal_force_N - charge * gradient * experiment.radii_m
    noise = rng.normal(0, 2e-15, size=charge.shape)
    phi = experiment.tangential_force_N + noise - noise.mean(axis=0)
    force = np.zeros((160, 8, 3))
    force[:, :, :2] = (
        radial[:, :, None] * experiment.radial_directions
        + phi[:, :, None] * experiment.tangential_directions
    )
    result = bo.evaluate_force_objective(
        force, charge, experiment, horizontal_objective_only=True,
        normalized_profile_objective=True, bootstrap_replicates=64, seed=17,
    )
    indices = bo.moving_block_indices(160, result.block_length, 64, np.random.default_rng(17))
    residuals = phi[indices].mean(axis=1) - experiment.tangential_force_N
    scores = 0.5 * np.sum(residuals**2, axis=1) / np.sum(experiment.tangential_force_N**2)
    assert result.radial_gradient_V_m2 == pytest.approx(gradient)
    assert result.raw_horizontal_component == pytest.approx(0, abs=1e-24)
    assert result.normal_component == pytest.approx(0, abs=1e-24)
    assert result.value == pytest.approx(-scores.mean())
    assert result.variance == pytest.approx(scores.var(ddof=1))


def test_constant_field_update_zeros_chain_mean_vertical_force():
    value = simulation.load_config(
        EXAMPLE_DIR / "async_constant_optimization_config.json"
    )
    case = simulation.evaluation_case(value, 0, 5.0, 1.0e14)
    charge = np.full((32, 8), -2.0e-15)
    nonexternal = np.zeros((32, 8, 3))
    nonexternal[:, :, 2] = 3.0e-13
    metadata = {
        "burn_in_step": 0,
        "iteration": 1,
        "geometry": {"quadratic_z_min_m": -2.0e-3, "quadratic_z_max_m": 3.0e-3},
    }
    field, detail = simulation.constant_field_for_mean_vertical_balance(
        value,
        case,
        metadata,
        {
            "charge_history_C": charge,
            "nonexternal_force_history_N": nonexternal,
        },
    )
    expected = -(value.dust_mass_kg * value.gravity_m_s2 + 3.0e-13) / -2.0e-15
    assert field.E0_V_m == pytest.approx(expected)
    assert field.alpha_V_m2 == 0.0
    assert field.beta_V_m3 == 0.0
    assert detail["predicted_chain_mean_vertical_force_N"] == pytest.approx(
        0.0, abs=1e-26
    )


def test_downstream_quadratic_fit_places_vertex_after_active_zone():
    z = np.linspace(-2.0e-3, 0.8e-3, 8)
    required = np.linspace(1800.0, 3900.0, 8)
    fitted = simulation.fit_required_field_constrained(
        z,
        required,
        0.01,
        2,
        active_z_min_m=-2.5e-3,
        active_z_max_m=1.5e-3,
        minimum_vertex_z_m=1.5e-3,
        vertex_region="downstream",
        maximum_field_V_m=1.0e4,
    )
    field = fitted.field.to_simulation(
        0.01,
        z_min_m=-2.5e-3,
        z_max_m=1.5e-3,
        minimum_vertex_z_m=1.5e-3,
        vertex_region="downstream",
    )
    field.validate_for_domain(0.01)
    vertex = -field.alpha_V_m2 / (2.0 * field.beta_V_m3)
    assert vertex >= field.z_max_m
    values = np.asarray([field.value_V_m(item) for item in np.linspace(field.z_min_m, field.z_max_m, 50)])
    assert np.all(np.diff(values) > 0.0)


def test_physical_vertical_objective_does_not_reward_large_sem():
    experiment = bo.ExperimentalForces(
        particle_ids=np.asarray([1, 2]),
        positions_m=np.asarray([[1.0e-4, 0.0, -1.0e-3], [0.0, 1.0e-4, 1.0e-3]]),
        tangential_force_N=np.zeros(2),
        normal_force_N=np.zeros(2),
        tangential_sigma_N=np.full(2, 1.0e-12),
        normal_sigma_N=np.full(2, 1.0e-12),
    )
    samples = 64
    forces = np.zeros((samples, 2, 3))
    charges = np.full((samples, 2), -1.0e-15)
    weight = 9.0e-12
    low_noise = np.full((samples, 2), 0.02 * weight)
    alternating = np.where(np.arange(samples)[:, None] % 2, 1.0, -1.0)
    high_noise = low_noise + alternating * np.asarray([[0.015, -0.015]]) * weight
    first = bo.evaluate_force_objective(
        forces,
        charges,
        experiment,
        vertical_force_history_N=low_noise,
        dust_weight_N=weight,
        physical_vertical_objective=True,
        bootstrap_replicates=64,
        seed=2,
    )
    second = bo.evaluate_force_objective(
        forces,
        charges,
        experiment,
        vertical_force_history_N=high_noise,
        dust_weight_N=weight,
        physical_vertical_objective=True,
        bootstrap_replicates=64,
        seed=2,
    )
    assert first.vertical_component == pytest.approx(0.5)
    assert second.vertical_component == pytest.approx(first.vertical_component)


def test_nonconverged_field_drift_inflates_gp_noise():
    converged = bo.objective_variance_with_field_drift(
        0.2, 3.0, 2.5, field_converged=True
    )
    unconverged = bo.objective_variance_with_field_drift(
        0.2, 3.0, 2.5, field_converged=False
    )
    assert converged == pytest.approx(0.2)
    assert unconverged == pytest.approx(0.45)


def test_gp_batch_contains_three_distinct_points():
    value = simulation.load_config(
        EXAMPLE_DIR / "updated_forces_batch_optimization_config.json"
    )
    raw = {
        "base_seed": value.base_seed,
        "batch_size": value.batch_size,
        "temperature_bounds_eV": value.temperature_bounds_eV,
        "density_bounds_m3": value.density_bounds_m3,
        "electron_sticking_bounds": value.electron_sticking_bounds,
        "acquisition_candidates": 64,
        "acquisition_fantasies": 16,
    }
    records = []
    for index, point in enumerate(
        np.asarray(
            [
                [3.0, 5.0e13, 0.2],
                [3.6, 1.0e14, 0.4],
                [4.2, 2.0e14, 0.6],
                [4.8, 4.0e14, 0.8],
                [5.4, 8.0e14, 0.9],
                [6.0, 2.0e15, 1.0],
            ]
        )
    ):
        records.append(
            {
                "electron_temperature_eV": point[0],
                "reference_density_m3": point[1],
                "electron_sticking_probability": point[2],
                "objective": 1.0 + 0.2 * index,
                "objective_variance": 0.05,
            }
        )
    batch = batch_runner.propose_gp_batch(raw, records, batch_number=5)
    assert len(batch) == 3
    scaled = [
        bo.scale_parameters(
            row[0],
            row[1],
            value.temperature_bounds_eV,
            value.density_bounds_m3,
            row[2],
            value.electron_sticking_bounds,
        )
        for row in batch
    ]
    assert min(
        np.linalg.norm(scaled[left] - scaled[right])
        for left in range(3)
        for right in range(left + 1, 3)
    ) > 1.0e-3


def test_local_exponential_configuration_and_initial_design():
    value = simulation.load_config(
        EXAMPLE_DIR / "local_exponential_optimization_config.json"
    )
    assert value.field_model == "exponential"
    assert value.temperature_bounds_eV == (4.0, 4.4)
    assert value.density_bounds_m3 == (2.4e14, 4.2e14)
    assert value.electron_sticking_bounds == (0.85, 1.0)
    assert value.confirmation_stage
    assert value.exponential_tail_minimum_sigma == 1.0
    assert value.output_dir.name == "results_exponential_local_tail_safe"
    design = local_runner.initial_design(value)
    assert len(design) == 8
    assert design[0] == pytest.approx((4.16989, 3.817201e14, 0.933916))
    assert design[1] == pytest.approx((4.24647, 2.805089e14, 1.0))
    assert design[2] == pytest.approx(
        (
            0.5 * (design[0][0] + design[1][0]),
            np.sqrt(design[0][1] * design[1][1]),
            0.5 * (design[0][2] + design[1][2]),
        ),
        rel=2.0e-6,
    )
    assert all(4.0 <= row[0] <= 4.4 for row in design)
    assert all(2.4e14 <= row[1] <= 4.2e14 for row in design)
    assert all(0.85 <= row[2] <= 1.0 for row in design)


def test_exponential_field_is_clamped_monotone_and_matches_jax_dispatch():
    field = ExponentialElectricFieldSI(
        E_infinity_V_m=4200.0,
        amplitude_V_m=900.0,
        length_m=1.0e-3,
        z_reference_m=-2.0e-3,
        z_min_m=-2.5e-3,
        z_max_m=1.0e-3,
    )
    field.validate_for_domain(8.0e-3)
    z = np.linspace(field.z_min_m, field.z_max_m, 31)
    values = np.asarray(axial_electric_field_values_V_m(field, jnp.asarray(z)))
    np.testing.assert_allclose(values, [field.value_V_m(float(item)) for item in z])
    assert np.all(np.diff(values) > 0.0)
    assert np.all(np.diff(values, n=2) < 0.0)
    assert field.derivative_V_m2(field.z_reference_m) > 0.0
    assert field.curvature_V_m3(field.z_reference_m) < 0.0
    assert field.derivative_V_m2(field.z_min_m - 1.0e-6) == 0.0
    assert field.curvature_V_m3(field.z_max_m + 1.0e-6) == 0.0
    assert field.value_V_m(-1.0) == pytest.approx(field.value_V_m(field.z_min_m))
    assert field.value_V_m(1.0) == pytest.approx(field.value_V_m(field.z_max_m))


def test_gls_exponential_fit_recovers_synthetic_field():
    expected = ExponentialElectricFieldSI(
        E_infinity_V_m=3900.0,
        amplitude_V_m=700.0,
        length_m=0.9e-3,
        z_reference_m=-2.0e-3,
        z_min_m=-2.5e-3,
        z_max_m=1.0e-3,
    )
    z = np.linspace(-2.0e-3, 0.4e-3, 8)
    target = np.asarray([expected.value_V_m(float(item)) for item in z])
    covariance = np.full((8, 8), 4.0)
    np.fill_diagonal(covariance, 25.0)
    fitted = bo.fit_required_field_exponential(
        z,
        target,
        active_z_min_m=expected.z_min_m,
        active_z_max_m=expected.z_max_m,
        z_reference_m=expected.z_reference_m,
        covariance_V2=covariance,
    )
    predicted = np.asarray([fitted.field.value_V_m(float(item)) for item in z])
    np.testing.assert_allclose(predicted, target, rtol=2e-3)
    assert fitted.field.length_m == pytest.approx(expected.length_m, rel=0.08)


def test_exponential_fit_enforces_tail_minimum_and_keeps_growing():
    z = np.linspace(-2.0e-3, 0.4e-3, 8)
    target = np.asarray([2500.0, 2900.0, 2970.0, 3010.0, 2980.0, 3090.0, 3130.0, 3200.0])
    covariance = np.eye(8) * 15.0**2
    minimum_tail = 3215.0
    fitted = bo.fit_required_field_exponential(
        z,
        target,
        active_z_min_m=-2.5e-3,
        active_z_max_m=1.9e-3,
        z_reference_m=z[0],
        covariance_V2=covariance,
        minimum_value_at_z_m=z[-1],
        minimum_value_V_m=minimum_tail,
    )
    assert fitted.field.value_V_m(z[-1]) >= minimum_tail - 1.0e-6
    assert fitted.field.value_V_m(1.9e-3) > fitted.field.value_V_m(z[-1])
    assert fitted.field.derivative_V_m2(z[-1]) > 0.0


def test_local_ranking_rejects_unsafe_tail():
    value = simulation.load_config(
        EXAMPLE_DIR / "local_exponential_optimization_config.json"
    )
    base = {
        "field_converged": True,
        "tail_safe": True,
        "vertical_rms_over_weight": 0.01,
        "vertical_max_abs_over_weight": 0.02,
        "horizontal_component": 1.0,
    }
    unsafe = dict(base, tail_safe=False, horizontal_component=0.1)
    assert local_runner.ranking_key(value, base)[0] == 0
    assert local_runner.ranking_key(value, unsafe)[0] == 1


def test_electron_sticking_scales_only_electron_charge_increment():
    charge = jnp.asarray([-2.0e-15])
    common = dict(
        charges_C=charge,
        modes=jnp.asarray([2]),
        absorbed_counts=jnp.asarray([3.0]),
        radii_m=jnp.asarray([5.25e-6]),
        superion_charge_C=2.0e-18,
        density_m3=1.0e14,
        electron_temperature_K=58000.0,
        ion_temperature_K=290.0,
        ion_mass_kg=6.6335209e-26,
        flow_speed_m_s=1000.0,
        dt_s=1.0e-8,
    )
    zero = np.asarray(update_dust_charges_C(**common, electron_sticking_probability=0.0))
    half = np.asarray(update_dust_charges_C(**common, electron_sticking_probability=0.5))
    full = np.asarray(update_dust_charges_C(**common, electron_sticking_probability=1.0))
    np.testing.assert_allclose(half - zero, 0.5 * (full - zero), rtol=2e-5)
    np.testing.assert_allclose(zero - np.asarray(charge), 3.0 * 2.0e-18, rtol=2e-5)


def test_expanded_geometry_has_exact_buffers_without_eight_debye_minimum():
    value = config()
    geometry = simulation.build_geometry(value, initial_case(value))
    lam = geometry.screening_length_m
    assert geometry.height_m == pytest.approx(geometry.chain_span_m + 0.002 + 3.0 * lam)
    assert geometry.quadratic_z_min_m == pytest.approx(-0.5 * geometry.height_m + lam)
    assert geometry.quadratic_z_max_m == pytest.approx(
        0.5 * geometry.height_m - 2.0 * lam
    )
    assert geometry.simulation_positions_m[
        0, 2
    ] - geometry.quadratic_z_min_m == pytest.approx(0.0005)
    assert geometry.quadratic_z_max_m - geometry.simulation_positions_m[
        -1, 2
    ] == pytest.approx(0.0015)
    assert geometry.chain_midpoint_z_m == pytest.approx(
        np.mean(geometry.simulation_positions_m[[0, -1], 2])
    )
    maximum_radius = np.max(
        np.linalg.norm(geometry.simulation_positions_m[:, :2], axis=1)
    )
    assert geometry.radius_m == pytest.approx(maximum_radius + 1.5 * lam)


def test_constant_field_roundtrips_to_mach_half():
    value = config()
    case = initial_case(value)
    field = simulation.constant_field_for_mach(value, case)
    mach = simulation.article_drift_mach(
        field,
        pressure_Pa=value.pressure_Pa,
        neutral_temperature_K=value.neutral_temperature_K,
        electron_temperature_K=case.electron_temperature_K,
        ion_mass_kg=value.ion_mass_kg,
    )
    assert mach == pytest.approx(0.5, rel=1.0e-12)


def test_experiment_reader_requires_force_uncertainties(tmp_path):
    invalid = tmp_path / "rotation_summary.csv"
    invalid.write_text("particle_id,x_m,y_m,z_m\n1,1e-4,0,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not rotation_summary"):
        bo.load_experimental_forces(invalid)
    experiment = bo.load_experimental_forces(config().experimental_force_csv)
    assert experiment.particle_ids.tolist() == list(range(1, 9))
    assert np.all(experiment.tangential_sigma_N > 0.0)
    assert np.all(experiment.normal_sigma_N > 0.0)


def test_projection_uses_experimental_radial_and_positive_tangential_directions():
    experiment = bo.load_experimental_forces(config().experimental_force_csv)
    radial = experiment.radial_directions
    tangent = experiment.tangential_directions
    history = np.zeros((2, 8, 3))
    history[:, :, :2] = 2.0 * radial + 3.0 * tangent
    tangential, normal = bo.project_xy_forces(history, experiment)
    np.testing.assert_allclose(tangential, 3.0)
    np.testing.assert_allclose(normal, 2.0)


def test_radial_gradient_and_correlated_bootstrap_include_charge_error():
    experiment = bo.load_experimental_forces(config().experimental_force_csv)
    rng = np.random.default_rng(441)
    samples = 320
    charge_mean = -1.4e-15 * np.linspace(0.9, 1.1, 8)
    gradient = 8.0e6
    charge = charge_mean + rng.normal(scale=2.0e-17, size=(samples, 8))
    tangential = experiment.tangential_force_N + rng.normal(
        scale=0.15 * experiment.tangential_sigma_N, size=(samples, 8)
    )
    normal = (
        experiment.normal_force_N
        - charge * gradient * experiment.radii_m
        + rng.normal(scale=0.08 * experiment.normal_sigma_N, size=(samples, 8))
    )
    force = np.zeros((samples, 8, 3))
    force[:, :, :2] = (
        normal[:, :, None] * experiment.radial_directions
        + tangential[:, :, None] * experiment.tangential_directions
    )
    result = bo.evaluate_force_objective(
        force, charge, experiment, bootstrap_replicates=96, seed=99
    )
    assert result.radial_gradient_V_m2 == pytest.approx(gradient, rel=0.05)
    assert result.radial_gradient_std_V_m2 > 0.0
    assert result.variance > 0.0
    assert result.block_length >= 1
    assert len(result.force_rows) == 8


def test_heteroscedastic_gp_and_noisy_ei_are_finite_and_bounded():
    x = np.asarray([[0.0, 0.0], [0.4, 0.2], [0.7, 0.8], [1.0, 1.0]])
    y = np.asarray([4.0, 1.5, 2.2, 5.0])
    noise = np.asarray([0.01, 0.2, 0.03, 0.5])
    gp = bo.HeteroscedasticGP().fit(x, y, noise)
    mean, variance = gp.predict(np.asarray([[0.5, 0.4]]))
    assert np.isfinite(mean[0])
    assert variance[0] > 0.0
    point, acquisition, probability = bo.propose_noisy_expected_improvement(
        gp, min(y), seed=42, candidate_count=64, fantasies=16
    )
    assert np.all((0.0 <= point) & (point <= 1.0))
    assert acquisition >= 0.0
    assert 0.0 <= probability <= 1.0


def test_three_dimensional_gp_and_parameter_transform_include_sticking():
    x = np.asarray(
        [[0.0, 0.0, 1.0], [0.3, 0.2, 0.7], [0.7, 0.8, 0.2], [1.0, 1.0, 0.0]]
    )
    gp = bo.HeteroscedasticGP().fit(x, np.asarray([3.0, 1.0, 2.0, 4.0]), np.full(4, 0.1))
    point, acquisition, probability = bo.propose_noisy_expected_improvement(
        gp, 1.0, seed=12, candidate_count=64, fantasies=16
    )
    assert point.shape == (3,)
    assert acquisition >= 0.0
    assert 0.0 <= probability <= 1.0
    scaled = bo.scale_parameters(5.0, 1.0e14, (3.0, 6.0), (5e13, 2e15), 0.6, (0.2, 1.0))
    restored = bo.unscale_parameters(scaled, (3.0, 6.0), (5e13, 2e15), (0.2, 1.0))
    assert restored == pytest.approx((5.0, 1.0e14, 0.6))


def test_vertical_objective_uses_total_force_uncertainty_and_exact_weight():
    experiment = bo.load_experimental_forces(config().experimental_force_csv)
    rng = np.random.default_rng(17)
    samples = 300
    force = np.zeros((samples, 8, 3))
    force[:, :, :2] = (
        experiment.normal_force_N[None, :, None] * experiment.radial_directions
        + experiment.tangential_force_N[None, :, None]
        * experiment.tangential_directions
    )
    charge = np.full((samples, 8), -3.0e-15)
    weight = 8.86e-12
    vertical = 0.01 * weight + rng.normal(scale=0.02 * weight, size=(samples, 8))
    result = bo.evaluate_force_objective(
        force,
        charge,
        experiment,
        vertical_force_history_N=vertical,
        dust_weight_N=weight,
        bootstrap_replicates=64,
        seed=3,
    )
    assert result.vertical_component > 0.0
    assert result.vertical_rms_over_weight == pytest.approx(
        np.sqrt(np.mean((np.mean(vertical, axis=0) / weight) ** 2))
    )
    assert result.value == pytest.approx(
        (result.tangential_component + result.normal_component + result.vertical_component) / 3
    )
    expected_physical = 0.5 * np.mean(
        (np.mean(vertical, axis=0) / (0.02 * weight)) ** 2
    )
    assert result.vertical_physical_component == pytest.approx(expected_physical)
    assert result.horizontal_component == pytest.approx(
        0.5 * (result.tangential_component + result.normal_component)
    )


def test_physical_vertical_score_does_not_reward_larger_sem():
    experiment = bo.load_experimental_forces(config().experimental_force_csv)
    samples = 240
    force = np.zeros((samples, 8, 3))
    charge = np.full((samples, 8), -3.0e-15)
    weight = 8.86e-12
    pattern = np.tile(np.asarray([-1.0, 1.0])[:, None], (samples // 2, 8))
    low_noise = 0.03 * weight + 0.002 * weight * pattern
    high_noise = 0.03 * weight + 0.02 * weight * pattern
    low = bo.evaluate_force_objective(
        force,
        charge,
        experiment,
        vertical_force_history_N=low_noise,
        dust_weight_N=weight,
        bootstrap_replicates=64,
        seed=11,
    )
    high = bo.evaluate_force_objective(
        force,
        charge,
        experiment,
        vertical_force_history_N=high_noise,
        dust_weight_N=weight,
        bootstrap_replicates=64,
        seed=11,
    )
    assert low.vertical_physical_component == pytest.approx(
        high.vertical_physical_component, rel=1e-12
    )
    assert low.vertical_component > high.vertical_component


def test_constrained_acquisition_switches_between_feasibility_and_objective():
    x = np.asarray([[0.0, 0.0, 0.0], [0.3, 0.4, 0.5], [0.8, 0.7, 0.9], [1.0, 1.0, 1.0]])
    noise = np.full(4, 0.02)
    objective = bo.HeteroscedasticGP().fit(x, np.asarray([3.0, 2.0, 1.0, 1.5]), noise)
    rms = bo.HeteroscedasticGP().fit(x, np.log([0.05, 0.025, 0.015, 0.03]), noise)
    maximum = bo.HeteroscedasticGP().fit(x, np.log([0.1, 0.06, 0.04, 0.07]), noise)
    for incumbent in (None, 1.0):
        point, acquisition, improvement, feasibility = bo.propose_constrained_noisy_expected_improvement(
            objective,
            rms,
            maximum,
            incumbent,
            rms_limit=0.02,
            maximum_limit=0.05,
            seed=77,
            candidate_count=64,
            fantasies=16,
        )
        assert point.shape == (3,)
        assert acquisition >= 0.0
        assert 0.0 <= improvement <= 1.0
        assert 0.0 <= feasibility <= 1.0


def test_parameter_transform_is_logarithmic_in_density_and_roundtrips():
    value = config()
    point = bo.scale_parameters(
        5.0, 1.0e14, value.temperature_bounds_eV, value.density_bounds_m3
    )
    temperature, density = bo.unscale_parameters(
        point, value.temperature_bounds_eV, value.density_bounds_m3
    )
    assert temperature == pytest.approx(5.0)
    assert density == pytest.approx(1.0e14)


def test_custom_vertex_bound_is_measured_from_chain_midpoint():
    value = config()
    case = initial_case(value)
    geometry = simulation.build_geometry(value, case)
    z = geometry.simulation_positions_m[:, 2]
    active_midpoint = 0.5 * (geometry.quadratic_z_min_m + geometry.quadratic_z_max_m)
    vertex = active_midpoint + 0.1e-3
    beta = -2.0e8
    field = simulation.QuadraticElectricFieldSI(
        E0_V_m=5000.0,
        alpha_V_m2=-2.0 * beta * vertex,
        beta_V_m3=beta,
        z_min_m=geometry.quadratic_z_min_m,
        z_max_m=geometry.quadratic_z_max_m,
        minimum_vertex_z_m=geometry.chain_midpoint_z_m,
    )
    field.validate_for_domain(geometry.height_m, lowest_dust_z_m=float(z[0]))
    assert field.minimum_vertex_z_m == pytest.approx(geometry.chain_midpoint_z_m)
    assert vertex > geometry.chain_midpoint_z_m


def test_default_vertex_bound_preserves_old_artifact_fingerprint():
    old = {"field": {"E0_V_m": 1000.0, "z_min_m": -1.0, "z_max_m": 1.0}}
    new = {
        "field": {
            "E0_V_m": 1000.0,
            "z_min_m": -1.0,
            "z_max_m": 1.0,
            "minimum_vertex_z_m": None,
        }
    }
    assert simulation.artifact_fingerprint(old) == simulation.artifact_fingerprint(new)


def test_slurm_is_single_rocky_three_day_gpu_job():
    text = (EXAMPLE_DIR / "slurm_optimization.sh").read_text(encoding="utf-8")
    assert "#SBATCH --partition=rocky" in text
    assert "#SBATCH --account=proj_1827" in text
    assert "#SBATCH --gres=gpu:1" in text
    assert "#SBATCH --time=3-00:00:00" in text
    assert "#SBATCH --array" not in text


def test_vertical_slurm_is_single_rocky_seven_day_gpu_job():
    text = (EXAMPLE_DIR / "slurm_vertical_optimization.sh").read_text(encoding="utf-8")
    assert "#SBATCH --partition=rocky" in text
    assert "#SBATCH --account=proj_1827" in text
    assert "#SBATCH --gres=gpu:1" in text
    assert "#SBATCH --time=7-00:00:00" in text
    assert "#SBATCH --array" not in text


def test_local_exponential_slurm_is_single_rocky_seven_day_gpu_job():
    text = (EXAMPLE_DIR / "slurm_local_exponential_optimization.sh").read_text(
        encoding="utf-8"
    )
    assert "#SBATCH --partition=rocky" in text
    assert "#SBATCH --account=proj_1827" in text
    assert "#SBATCH --gres=gpu:1" in text
    assert "#SBATCH --time=7-00:00:00" in text


def test_updated_force_slurm_is_one_weekly_three_gpu_job():
    text = (
        EXAMPLE_DIR / "slurm_updated_forces_batch_optimization.sh"
    ).read_text(encoding="utf-8")
    assert "#SBATCH --partition=rocky" in text
    assert "#SBATCH --account=proj_1827" in text
    assert "#SBATCH --gres=gpu:3" in text
    assert "#SBATCH --ntasks=1" in text
    assert "#SBATCH --time=7-00:00:00" in text
    assert "#SBATCH --array" not in text


def test_async_constant_slurm_and_nonbarrier_dispatcher():
    text = (EXAMPLE_DIR / "slurm_async_constant_optimization.sh").read_text(
        encoding="utf-8"
    )
    assert "#SBATCH --partition=rocky" in text
    assert "#SBATCH --account=proj_1827" in text
    assert "#SBATCH --gres=gpu:3" in text
    assert "#SBATCH --ntasks=1" in text
    assert "#SBATCH --time=7-00:00:00" in text
    source = (EXAMPLE_DIR / "run_async_constant_optimization.py").read_text(
        encoding="utf-8"
    )
    assert "process.poll()" in source
    assert "CUDA_VISIBLE_DEVICES" in source
    assert "Kriging-believer fantasies" in source
    assert "process.wait()" not in source


def test_postprocessing_declares_complete_png_pdf_report_set():
    text = (EXAMPLE_DIR / "postprocess.py").read_text(encoding="utf-8")
    for stem in (
        "optimization_history",
        "gp_posterior",
        "best_force_comparison",
        "best_normal_force_decomposition",
        "best_inner_iterations",
        "best_density_potential_maps",
    ):
        assert stem in text
    assert 'f"{stem}.png"' in text
    assert 'f"{stem}.pdf"' in text
    assert "vertical_optimization_diagnostics" in text
    assert "validation_comparison" in text


def test_local_exponential_postprocessing_declares_complete_report_set():
    text = (EXAMPLE_DIR / "postprocess_local_exponential.py").read_text(
        encoding="utf-8"
    )
    for stem in (
        "local_search_trajectory",
        "gp_local_exponential_slices",
        "constrained_optimization_diagnostics",
        "best_force_comparison",
        "best_exponential_field_and_convergence",
        "anchors_42_52_vs_best",
    ):
        assert stem in text
    assert 'for extension in ("png", "pdf")' in text


def test_horizontal_fit_reports_measured_vertical_force_and_refitted_radial_error():
    # With one grain and fixed charge, a free gradient fits the observed radius
    # component exactly. Across replicates its corrected force follows the target.
    experiment = bo.ExperimentalForces(
        np.array([1]), np.array([[1.e-4, 0., 0.]]),
        np.array([1.e-14]), np.array([-2.e-14]), np.array([1.e-15]), np.array([2.e-15]),
    )
    rng = np.random.default_rng(362)
    force = rng.normal(0., 2.e-13, (128, 1, 3))
    charge = np.full((128, 1), -1.e-15)
    vertical = force[:, :, 2] + 1.e-12
    kwargs = dict(bootstrap_replicates=512, seed=45)
    reference = bo.evaluate_force_objective(force, charge, experiment, **kwargs)
    checked = bo.evaluate_force_objective(
        force, charge, experiment, vertical_force_history_N=vertical, dust_weight_N=1.e-12,
        horizontal_objective_only=True, **kwargs,
    )
    assert checked.value == reference.horizontal_component
    assert checked.horizontal_variance == reference.horizontal_variance
    row = checked.force_rows[0]
    np.testing.assert_allclose(row["mean_vertical_force_N"], vertical.mean(), atol=0.)
    np.testing.assert_allclose(row["corrected_normal_sem_N"], 2.e-15, rtol=.12, atol=0.)
