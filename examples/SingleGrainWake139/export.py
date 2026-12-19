"""Build portable models, validation data and figures from completed runs."""
import argparse
import json
from pathlib import Path

import numpy as np
from common import E, HERE, MIN_R, REF, save
from analyse import report, maps, draws, pool, write_table
from models import Model, fit_pair, fit_single
from refine import group_by


def build_wake(root, rows, fields, nboot):
    model_dir = root / "models"
    if len(fields) < 7:
        return {"status": "fewer than seven distinct charge levels"}
    rng = np.random.default_rng(139)
    x, z = fields[0]["rho_m"], fields[0]["z_m"]
    charges = np.array([m["q_e"] * E for m in fields])
    f, s = np.array([m["drag_fN"] for m in fields]).T * 1e-15
    phi, err = [np.stack([m[key] for m in fields]) for key in ("phi_V", "se_V")]
    table, (Wx, Wz, Wq, Wf) = fit_single(x, z, charges, phi, err, f, s)
    # Only blend to zero once the outer strip is compatible with noise.
    outer = (x[None, :] >= 0.85 * x[-1]) | (abs(z[:, None]) >= 0.85 * z[-1])
    edge_z = np.abs(phi[:, outer]) / np.maximum(err[:, outer], 1e-15)
    edge = float(np.quantile(edge_z, 0.95))
    table.update(verified=False)
    np.savez_compressed(model_dir / "wake.npz", **table)
    model = Model(model_dir)
    groups = group_by([r for r in rows if r["kind"] == "fixed" and r["role"] == "train"], ["q_e"])
    empty = [r for r in rows if r["kind"] == "control"]
    check = list(
        maps(
            root,
            [dict(r, role="train") for r in rows if r["role"] == "test" and r["kind"] == "fixed"]
            + empty,
        )
    )
    val = []
    R, Z = np.meshgrid(x, z)
    interior = (~outer) & (np.hypot(R, Z) >= REF["dust_diameter_m"] / 2)
    for m in check:
        Q = m["q_e"] * E
        pred = model.evaluate(R[interior], Z[interior], Q, allow_unverified=True)
        residual = pred - m["phi_V"][interior]
        diff = float(model.drag(Q, allow_unverified=True) * 1.0e15 - m["drag_fN"][0])
        val.append(
            dict(
                q_e=m["q_e"],
                rmse_V=float(np.sqrt(np.mean(residual ** 2))),
                rms_scaled=float(
                    np.sqrt(np.mean((residual / np.maximum(m["se_V"][interior], 1e-15)) ** 2))
                ),
                drag_residual_fN=diff,
                drag_z=abs(diff) / max(1.0e-18, m["drag_fN"][1]),
            )
        )
    write_table(root / "analysis" / "wake_validation.csv", val)
    # Store coefficient samples, not an ensemble of full-resolution maps.
    # Cache blocks to avoid reading all archives at each bootstrap draw.
    cache = {}
    for r in empty + sum(groups.values(), []):
        with np.load(root / "runs" / r["id"] / "stats.npz") as a:
            cache[r["id"]] = a["map_blocks_V"]

    def sample(group):
        sims = []
        for r in group:
            b = cache[r["id"]]
            sims.append(b[rng.integers(len(b), size=len(b))].mean(axis=0))
        return np.mean(sims, axis=0)

    coeff = []
    for _ in range(nboot):
        bg = sample(empty)
        p = np.stack([sample(groups[(m["q_e"],)]) - bg for m in fields])
        coeff.append(np.einsum("iq,jz,kr,qzr->kji", Wq, Wz, Wx, p, optimize=True))
    fb = Wf @ np.stack([draws(root, groups[(m["q_e"],)], "F_fN")[:nboot] for m in fields]) * 1.0e-15
    np.savez_compressed(root / "analysis" / "wake_boot.npz", c=coeff, force=fb.T)
    passed = (
        len(val) >= 2
        and edge < 2.5
        and all(v["rms_scaled"] < 2 and v["drag_z"] < 3 for v in val)
        and not any(m["warnings"] for m in fields + check)
    )
    # The decision to validate spatial tails and curvature also needs physical checks.
    return dict(
        levels=len(fields),
        holdout=val,
        edge_z95=edge,
        validation_passed=passed,
        cv=np.asarray(table["cv"]).tolist(),
        status="review spatial tails and curvature",
    )


def build_pair(root, rows, nboot):
    folder = root / "models"
    cert = root / "analysis" / "boundary.json"
    confirmed = cert.exists()
    domain = cert if confirmed else cert.with_name("interior_domain.json")
    if not domain.exists():
        return {"status": "no confirmed far boundary or provisional domain"}
    boundary = json.loads(domain.read_text())
    if boundary.get("boundary_confirmed", confirmed) != confirmed:
        raise ValueError("inconsistent boundary status")
    q0 = boundary["q_e"]
    free = [r for r in rows if r["kind"] == "free" and r["role"] == "train"]
    if any(r["q_e"] != q0 for r in rows if r["kind"] == "pair"):
        raise ValueError("pair data and domain use different reference charges")
    group = group_by(
        [r for r in rows if r["kind"] == "pair" and r["role"] in ("train", "boundary")],
        ["rho_m", "z_m"],
    )
    if len(group) < 65:
        return {"status": "insufficient spatial coverage"}
    coords = np.array(list(group))
    mu, sem = np.array([pool(s, "Q_e") for s in group.values()]).T
    from target import reference_samples

    base = reference_samples(root, free)
    table, W = fit_pair(*coords.T, (mu - q0) * E, sem * E)
    table.update(
        q0=q0 * E,
        angles=boundary["angles_rad"],
        limits=boundary["inner_m"],
        width=boundary["taper_m"],
        boundary_confirmed=confirmed,
        verified=False,
    )
    np.savez_compressed(folder / "pair.npz", **table)
    model = Model(folder)
    val = []
    for r in rows:
        if r["kind"] != "pair" or r["role"] != "test":
            continue
        val_q = model.evaluate(r["rho_m"], r["z_m"], allow_unverified=True) / E
        diff = float(val_q - r["Q_e_mean"])
        val.append(
            dict(
                rho_m=r["rho_m"],
                z_m=r["z_m"],
                delta_e=diff,
                zscore=diff / max(1e-9, np.hypot(r["Q_e_se"], base.std())),
            )
        )
    write_table(root / "analysis" / "pair_validation.csv", val)
    samples = np.stack([draws(root, s)[:nboot] for s in group.values()])
    boot = (W @ ((samples - base[:nboot]) * E)).T.reshape((nboot,) + table["c"].shape)
    np.savez_compressed(root / "analysis" / "pair_boot.npz", c=boot, q0=base[:nboot] * E)
    passed = (
        len(val) >= 8
        and np.sqrt(np.mean([v["zscore"] ** 2 for v in val])) < 2
        and all(abs(v["zscore"]) < 4 for v in val)
    )
    return dict(
        points=len(group),
        holdout=val,
        boundary_confirmed=confirmed,
        holdout_passed=bool(passed),
        validation_passed=confirmed and bool(passed),
        cv=float(table["cv"]),
        status="review derivatives and geometric coverage"
        if confirmed
        else "interior preview only, 1% boundary unconfirmed, no extrapolation",
    )


def profiles(root, model, name, points, q):
    """Derivative bands conditional on the chosen knots and smoothing penalties."""
    r, z = points
    with np.load(root / "analysis" / (name + "_boot.npz")) as arch:
        ensemble = dict(arch)
    data = model.tables[name]

    def evaluate():
        value, g, h = model.evaluate(r, z, q, derivatives=True, allow_unverified=True)
        return np.stack([value, g[:, 0], g[:, 1], h[:, 0, 0], h[:, 0, 1], h[:, 1, 1]])

    center = evaluate()
    bootstrap = []
    try:
        for i, c in enumerate(ensemble["c"]):
            model.tables[name] = dict(data, c=c)
            if name == "pair":
                model.tables[name]["q0"] = ensemble["q0"][i]
            bootstrap.append(evaluate())
    finally:
        model.tables[name] = data
    low, high = np.quantile(bootstrap, [0.025, 0.975], axis=0)
    return center, low, high


def finish(root, smoke=False, nboot=64):
    rows = report(root, smoke)
    fields = list(maps(root, rows))
    from figures import raw_figures, fit_figures

    raw_figures(root, rows, fields)
    if smoke:
        return
    folder = root / "models"
    folder.mkdir(exist_ok=True)
    result = dict(wake=build_wake(root, rows, fields, nboot), pair=build_pair(root, rows, nboot))
    import hashlib

    for name, detail in result.items():
        if "validation_passed" in detail:
            detail["sha256"] = hashlib.sha256((folder / (name + ".npz")).read_bytes()).hexdigest()
    save(root / "analysis" / "validation.json", result)
    model = Model(folder)
    for name, detail in result.items():
        if "validation_passed" in detail:
            fit_figures(root, model, name, rows, fields, profiles)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=HERE / "results")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--bootstrap", type=int, default=64)
    args = p.parse_args()
    if not 16 <= args.bootstrap <= 4096:
        p.error("choose 16 to 4096 bootstrap refits")
    finish(args.root, args.smoke, args.bootstrap)
