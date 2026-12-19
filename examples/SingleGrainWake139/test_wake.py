"""Offline tests; no scheduler, cluster, or production runs."""
import json
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REF, MIN_R, E, K, case, pilot, geometry, save
from analyse import fold_planes, simultaneous, stats
from models import Model, fit_pair, fit_single
from refine import polar, propose, next_fixed
from export import build_pair, profiles


def test_pilot():
    jobs = pilot()
    assert len({j["seed"] for j in jobs}) == 6
    assert [j["kind"] for j in jobs] == ["free"] * 3 + ["control", "fixed", "fixed"]
    assert [j["q_e"] for j in jobs[-2:]] == [-4650, -3925]
    assert REF["field"]["E0_V_m"] == pytest.approx(1692.49837258294)
    assert REF["steps"] * REF["dt_s"] == pytest.approx(222.507549e-6)
    assert REF["resolved_charging_substeps"] == 379
    with pytest.raises(ValueError):
        case("pair", q=-4200, z=49e-6)
    for angle in np.linspace(0, np.pi, 15):
        xy = polar(angle, 0.05)
        a, b = geometry(case("pair", 0, -4200, *xy))[-1]
        assert np.linalg.norm(np.subtract(a[0], b[0])) == pytest.approx(MIN_R, abs=2e-12)
        assert a[1] == -4200 and b[1] is None


def test_stats():
    rng = np.random.default_rng(98)
    x = rng.normal(size=6000)
    white, _ = stats(x, rng)
    repeated, _ = stats(np.repeat(x, 10), rng)
    assert repeated["se"] > white["se"] * 0.7
    assert repeated["n_eff"] < len(x) * 1.2
    b = rng.normal(-4300.0, 3, 4096)
    values = [rng.normal(-4300.0, s, 4096) for s in [4, 32]] + [rng.normal(-4200.0, 5, 4096)]
    assert [j[2] for j in simultaneous(b, values)] == ["inside", "uncertain", "outside"]
    assert simultaneous(rng.normal(-4300.0, 25, 4096), values[:1])[0][2] == "uncertain"
    p = fold_planes(np.arange(2 * 2 * 7 * 9).reshape(2, 2, 7, 9))
    assert p.shape == (2, 4, 7, 5)
    assert (p[:, 0, :, 0] == p[:, 2, :, 0]).all()


def test_charge_grid():
    rows = []
    for q in (-4650, -3925):
        rows.append(dict(q_e=q, wake_mV_mean=q, side_mV_mean=0.0, wake_mV_se=1.0, side_mV_se=1.0))
    assert next_fixed(rows, -5000)[0][0]["q_e"] == -5000
    assert next_fixed(rows, -4200)[0][0]["q_e"] == pytest.approx(-4287.5)


def test_wake_derivatives(tmp_path):
    x = np.linspace(0, 0.0012, 19)
    z = np.linspace(-0.003, 0.003, 33)
    q = np.linspace(-4650, -3925, 8) * E
    phi = (
        0.015
        * np.exp(-((x / 0.0007) ** 2 + (z[:, None] / 0.0014) ** 2))[None, :, :]
        * (q / q.mean())[:, None, None]
    )
    m, _ = fit_single(x, z, q, phi, np.full_like(phi, 0.0001), q, np.full_like(q, 1e-17))
    np.savez(tmp_path / "wake.npz", **m, verified=True)
    model = Model(tmp_path)
    assert model.drag(q[3]) == pytest.approx(q[3], abs=1e-19)
    with pytest.raises(ValueError):
        model.drag(0.0)
    with pytest.raises(ValueError):
        model.evaluate(0.0, 0.0, q[1])
    assert model.evaluate(0.01, 0.0, q[1]) == 0.0
    assert model.xyz(0.01, 0.0, 0.0, q[1], total=True) == pytest.approx(K * q[1] / 0.01)
    assert abs(model.evaluate(0.0, 0.0005, q[2], derivatives=True)[1][0]) < 1e-6
    _, g3, h3 = model.gradient_xyz(0.0, 0.0, 0.0005, q[2])
    assert np.max(abs(g3[:2])) < 1.0e-6
    assert h3[0, 0] == pytest.approx(h3[1, 1])
    for r in (0.00024, 0.00112):
        h = 2e-9
        f, g, H = model.evaluate(r, 0.00042, q[2], total=True, derivatives=True)
        plus, minus = [
            model.evaluate(r + i * h, 0.00042, q[2], total=True, derivatives=True) for i in (1, -1)
        ]
        np.testing.assert_allclose(g[0], (plus[0] - minus[0]) / (2 * h), rtol=1e-4)
        np.testing.assert_allclose(H[0], (plus[1] - minus[1]) / (2 * h), rtol=1e-4)


@pytest.mark.parametrize("uncertain", [False, True])
def test_synthetic_campaign(tmp_path, monkeypatch, uncertain):
    """Use analytic fixture statistics, never send tasks."""
    (tmp_path / "analysis").mkdir()
    (tmp_path / "models").mkdir()
    rows = []
    jobs = pilot()
    target = None
    if uncertain:
        target = {"q_e": -4300.0, "se_e": 14.0}
        monkeypatch.setattr("target.charge_levels", lambda fixed: next_fixed(fixed, -4300))
        monkeypatch.setattr(
            "refine.simultaneous",
            lambda base, values, look: [(-0.02, 0.02, "uncertain")] * len(values),
        )
    for k in range(25):
        for j in jobs:
            path = tmp_path / "runs" / j["id"]
            path.mkdir(parents=True)
            q = -4300
            if j["kind"] == "pair":
                q += 150 * np.exp(-np.hypot(j["rho_m"], j["z_m"]) / 0.0003)
            r = dict(
                j,
                Q_e_mean=q,
                Q_e_se=5.0,
                Q_e_drift=0.0,
                wake_mV_mean=(j["q_e"] or 0) / 10,
                wake_mV_drift=0.0,
                wake_mV_se=1.0,
                side_mV_mean=0.0,
                side_mV_se=1.0,
                F_fN_mean=0.0,
                F_fN_se=1.0,
                smoke=False,
            )
            np.savez(
                path / "stats.npz", Q_e_boot=np.random.default_rng(j["seed"]).normal(q, 5.0, 4096)
            )
            rows.append(r)
        jobs, reason = propose(tmp_path, rows, commit=True, target=target)
        if uncertain and (tmp_path / "analysis/interior_domain.json").exists():
            assert not (tmp_path / "analysis/boundary.json").exists()
            assert all(j["role"] != "confirm" for j in jobs)
            state_file = tmp_path / "analysis/validation_state.json"
            state = json.loads(state_file.read_text())
            assert state["look"] == 5 and not state["pending"]
            if rows[-1]["role"] == "confirm":
                # Resume the old controller's last checkpoint with stale repeat requests.
                state["pending"] = [case("pair", 5, -4300, 0, 0.003, "confirm")]
                save(state_file, state)
                assert propose(tmp_path, rows, target=target)[0] == jobs
                assert json.loads(state_file.read_text()) == state
                assert propose(tmp_path, rows, commit=True, target=target)[0] == jobs
        if not jobs:
            break
    assert "sampling complete" in reason.lower(), reason
    assert len(rows) < 400
    data = build_pair(tmp_path, rows, 16)
    assert data["points"] >= 65
    model = Model(tmp_path / "models")

    def sample(r, z):
        return model.evaluate(r, z, derivatives=True, allow_unverified=True)

    with pytest.raises(ValueError):
        sample(1.0e-6, 0.0)
    if uncertain:
        assert not data["validation_passed"] and not data["boundary_confirmed"]
        assert len(data["holdout"]) == 24
        assert np.isfinite(sample(0.0, 0.00035)[0])
        for value in sample(0.0, 0.006):
            assert np.isnan(value).all()
        with pytest.raises(ValueError, match="provisional"):
            model.evaluate(0.0, 0.00035)
        return
    assert sample(0.0, 0.006)[0] / E == pytest.approx(-4300)
    assert sample(0.0, 0.006)[2].max() == 0
    for x, z in [(0.00018, 0.00039), (0.00148, -0.00052)]:
        h = 1e-9
        _, g, H = sample(x, z)
        lp = sample(x + h, z)
        lm = sample(x - h, z)
        np.testing.assert_allclose(g[0], (lp[0] - lm[0]) / 2 / h, rtol=1e-4, atol=1e-21)
        np.testing.assert_allclose(H[0], (lp[1] - lm[1]) / 2 / h, rtol=1e-4, atol=1e-18)
    grid = np.linspace(0.00005, 0.001, 31)
    mean, lo, hi = profiles(tmp_path, model, "pair", (grid, grid * 0), None)
    assert mean.shape == (6, len(grid)) and (hi >= lo).all()


def test_dry_pilot_does_not_submit(tmp_path, monkeypatch):
    import campaign
    from types import SimpleNamespace

    def fail(*args, **kwargs):
        pytest.fail("dry-run must not launch a subprocess")

    monkeypatch.setattr(campaign.subprocess, "run", fail)
    args = SimpleNamespace(
        root=tmp_path, phase="pilot", dry_run=True, batch=6, parallel=3, minutes=45
    )
    campaign.main(args)
    assert not list(tmp_path.iterdir())
    args.phase = "refine"
    args.gpu_hours = None
    with pytest.raises(SystemExit):
        campaign.main(args)


def test_accounting(tmp_path, monkeypatch):
    import campaign

    monkeypatch.setattr(campaign.shutil, "which", lambda _: True)
    lines = ["251_0|103|COMPLETED|", "251_1|25|RUNNING|"]
    monkeypatch.setattr(campaign.subprocess, "check_output", lambda *a, **k: "\n".join(lines))
    f = tmp_path / "batches" / "1.json"
    save(f, dict(phase="refine", count=2, id="251"))
    with pytest.raises(SystemExit):
        campaign.status(tmp_path)
    lines[1] = "251_1|29|TIMEOUT|"
    assert campaign.status(tmp_path) == 132
    save(tmp_path / "batches" / "2.json", dict(phase="pilot", count=6, id="102", elapsed=100))
    assert campaign.status(tmp_path) == 132


def test_wake_export(tmp_path):
    from export import build_wake
    from analyse import maps
    from figures import fit_figures

    (tmp_path / "analysis").mkdir()
    (tmp_path / "models").mkdir()
    rows = []
    x = np.linspace(0, 0.0012, 15)
    z = np.linspace(-0.003, 0.003, 31)
    rng = np.random.default_rng(139)
    tests = [case("fixed", q=q, role="test") for q in [-4400.0, -4100.0]]
    for j in [case("control")] + [case("fixed", q=q) for q in np.linspace(-4650, -3925, 7)] + tests:
        folder = tmp_path / "runs" / j["id"]
        folder.mkdir(parents=True)
        q = j["q_e"] or 0.0
        field = (
            0.01
            * (q / -4300.0)
            * np.exp(-((x / 0.0004) ** 2 + ((z[:, None] - 0.0004) / 0.0006) ** 2))
        )
        rows.append(dict(j, F_fN_mean=q / 100, F_fN_se=0.2, warnings=[]))
        np.savez(
            folder / "stats.npz",
            rho_m=x,
            z_m=z,
            mean_V=field,
            se_V=np.full_like(field, 0.0001),
            rays_V=np.tile(field, (4, 1, 1)),
            map_blocks_V=field + rng.normal(0, 0.0002, (10, len(z), len(x))),
            F_fN_boot=rng.normal(q / 100, 0.2, 4096),
        )
    fields = list(maps(tmp_path, rows))
    summary = build_wake(tmp_path, rows, fields, 16)
    assert len(summary["holdout"]) == 2
    save(tmp_path / "analysis" / "validation.json", summary)
    model = Model(tmp_path / "models")
    fit_figures(tmp_path, model, "wake", rows, fields, profiles)
    assert (tmp_path / "figures" / "wake_comparison.pdf").stat().st_size > 1000


def test_target_manifest_and_resume(tmp_path):
    from target import next_batch, bind, first_batch

    cfg = dict(q_e=-4462.1, se_e=14.0, background="example")
    jobs, _ = next_batch(tmp_path, [], cfg)
    assert len(jobs) == 12 and len({j["seed"] for j in jobs}) == 12
    assert sum(j["kind"] == "pair" for j in jobs) == 5
    assert sum(j["kind"] == "fixed" for j in jobs) == 4
    for j in jobs:
        assert bind(j, cfg) == j
        if j["kind"] == "pair":
            assert geometry(j)[-1][0][1] == cfg["q_e"]
    pending, _ = next_batch(tmp_path, jobs[:6], cfg)
    assert pending == jobs[6:]
    all_rows = [dict(j, smoke=False, Q_e_mean=-4470.0, Q_e_se=30.0) for j in jobs]
    followup, note = next_batch(tmp_path, all_rows, cfg)
    assert {j["role"] for j in followup} == {"volume", "dt", "position"}
    assert all(j["target_background"] == "example" for j in followup)


def test_frozen_charge_draws(tmp_path):
    from target import reference_samples, sha

    samples = np.linspace(-4500, -4400, 4096)
    file = tmp_path / "q0_boot.npy"
    np.save(file, samples)
    save(tmp_path / "target.json", dict(bootstrap_sha256=sha(file)))
    np.testing.assert_allclose(reference_samples(tmp_path, []), samples)
    np.save(file, samples + 1.0)
    with pytest.raises(ValueError):
        reference_samples(tmp_path, [])


def test_charge_only_reduction(tmp_path):
    from analyse import reduce_run

    j = case("pair", q=-4462, z=0.00035)
    charges = np.random.default_rng(37).normal(-4400, 120, (500, 2)) * E
    np.savez(tmp_path / "raw.npz", charge_C=charges)
    row, arrays = reduce_run(
        tmp_path, dict(job=j, elapsed_s=3.0, burn=100, smoke=True, charge_only=True)
    )
    assert row["Q_e_mean"] == pytest.approx(charges[100:, 1].mean() / E)
    assert "F_fN_mean" not in row


def test_target_reserves_one_batch(tmp_path, monkeypatch):
    import campaign
    import target
    from types import SimpleNamespace

    sent = []
    args = SimpleNamespace(
        root=tmp_path,
        source=tmp_path / "source",
        phase="target",
        dry_run=False,
        auto=False,
        one_batch=False,
        minutes=60,
        parallel=4,
        gpu_hours=4.0,
        batch=12,
    )
    monkeypatch.setattr(campaign.shutil, "which", lambda _: True)
    monkeypatch.setattr(
        target,
        "initialize",
        lambda *a, **k: dict(
            q_e=-4462.0, se_e=14.0, background="example", sources=[1, 2], averaged_snapshots=20
        ),
    )
    monkeypatch.setattr(campaign, "submit", lambda root, jobs, args: sent.append(jobs))
    campaign.main(args)
    assert len(sent) == 1 and len(sent[0]) == 4


def test_target_error_control():
    from target import charge_levels

    levels = np.linspace(-4650, -3925, 4)
    rows = [
        dict(q_e=q, wake_mV_mean=q / 50, wake_mV_se=0.2, side_mV_mean=0.0, side_mV_se=0.2)
        for q in levels
    ]
    jobs, _ = charge_levels(rows)
    assert len(jobs) == 3
    assert sorted(j["q_e"] for j in jobs) == pytest.approx((levels[:-1] + levels[1:]) / 2)
