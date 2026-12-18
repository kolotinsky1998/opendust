"""Statistical reduction of a campaign, including a stand-alone six-run pilot."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from common import REF, E, HERE, digest, save, complete, pilot

sys.path.insert(0, str(HERE.parents[1] / "src"))
from opendust_jax.correlation_analysis import estimate_correlated_mean

NBOOT = 4096


def blocks(y, n):
    # All samples used; keep the spatial field intact across each resampling.
    n = min(len(y), max(2, n))
    return np.array([a.mean(axis=0, dtype=float) for a in np.array_split(y, n)])


def stats(y, rng):
    y = np.asarray(y, float)
    est = estimate_correlated_mean(y, 1.0)
    m = len(y)
    size = max(1, int(np.ceil(2 * est.statistical_inefficiency)))
    b = blocks(y, m // size)
    wider = blocks(y, len(b) // 2)
    se = max(
        est.standard_error, b.std(ddof=1) / np.sqrt(len(b)), wider.std(ddof=1) / np.sqrt(len(wider))
    )
    idx = rng.integers(len(b), size=(NBOOT, len(b)))
    boot = b[idx].mean(axis=1)
    if boot.std() > 0:
        boot = (boot - boot.mean()) * (se / boot.std()) + y.mean()
    # Contrast overlapping windows as a single weighted statistic.
    cut = max(1, round(m / 8))
    change = y[cut:].mean() - y.mean()
    shift_se = se * np.sqrt(cut / (m - cut))
    drift = max(est.stationarity_z_score or 0.0, abs(change) / max(1.0e-30, shift_se))
    return (
        dict(
            mean=float(y.mean()),
            se=float(se),
            n_eff=float(est.effective_sample_size),
            blocks=len(b),
            split_z=float(est.stationarity_z_score or 0),
            window_change=float(change),
            drift=float(drift),
        ),
        boot,
    )


def fold_planes(planes):
    """Return four signed half-planes including their common axis."""
    c = planes.shape[-1] // 2
    return np.concatenate((planes[..., c:], planes[..., c::-1]), axis=1)


def reduce_run(path, meta):
    job = meta["job"]
    rng = np.random.default_rng(job["seed"])
    out = {}
    row = {**job, "elapsed_s": meta["elapsed_s"], "burn": meta["burn"], "smoke": meta["smoke"]}
    start = row["burn"]
    with np.load(path / "raw.npz") as data:
        histories = {}
        if job["kind"] != "control" and not meta.get("charge_only"):
            histories["F_fN"] = (
                data["orbit_N"][start:, -1, 2].astype(float) + data["collection_N"][start:, -1, 2]
            ) * 1.0e15
        if job["kind"] in ("free", "pair", "solo"):
            histories["Q_e"] = data["charge_C"][start:, -1].astype(float) / E
        if "potential_V" in data:
            x, z = data["x_m"].astype(float), data["z_m"].astype(float)
            rho = x[len(x) // 2 :]
            p = fold_planes(data["potential_V"])
            out.update(rho_m=rho, z_m=z, rays_V=p.mean(axis=0, dtype=float))
            field = p.mean(axis=1, dtype=float)
            mask = (rho[None, :] <= 0.00025) & (z[:, None] > 0) & (z[:, None] <= 0.0008)
            histories["wake_mV"] = field[:, mask].mean(axis=1) * 1e3
            histories["side_mV"] = (
                field[:, (abs(z[:, None]) < 0.00045) & (rho[None, :] > 0.00035)].mean(axis=1) * 1e3
            )
        for name, y in histories.items():
            values, out[name + "_boot"] = stats(y, rng)
            row.update({name + "_" + k: v for k, v in values.items()})
        if "potential_V" in data:
            n = min(row["wake_mV_blocks"], row["side_mV_blocks"], 64)
            b = blocks(field, n)
            big = blocks(field, n // 2)
            out.update(
                map_blocks_V=b,
                mean_V=field.mean(axis=0),
                se_V=np.maximum(
                    b.std(axis=0, ddof=1) / np.sqrt(len(b)),
                    big.std(axis=0, ddof=1) / np.sqrt(len(big)),
                ),
            )
            row["map_blocks"] = len(b)
            # Symmetry check on a finite wake volume, not on a noisy pixel.
            curves = p[:, :, mask].mean(axis=2, dtype=float)
            dif = blocks(curves - curves.mean(axis=1, keepdims=True), n)
            row["symmetry_z"] = float(
                np.max(
                    abs(dif.mean(axis=0))
                    / np.maximum(dif.std(axis=0, ddof=1) / np.sqrt(len(dif)), 1.0e-15)
                )
            )
    row["warnings"] = [
        k
        for k, v in row.items()
        if (k.endswith("_drift") and v > 3)
        or (k == "symmetry_z" and v > 4)
        or (k.endswith("_blocks") and v < 5)
        or (k.endswith("_n_eff") and v < 8)
    ]
    return row, out


def records(root, smoke=False):
    from target import config, bind

    target = config(root)
    rows = []
    for file in sorted((root / "runs").glob("*/done.json")):
        meta = json.loads(file.read_text())
        job = meta["job"]
        if target and (
            job != bind(job, target)
            or (job["scale"] == 1 and meta["background"] != target["background"])
        ):
            raise ValueError(f"foreign background or trajectory in {file}")
        if not target and "target_background" in job:
            raise ValueError("missing target.json")
        if meta["smoke"] != smoke or job["reference"] != digest(REF):
            raise ValueError(f"mixed configurations or test data: {file}")
        cache = file.parent / "stats.json"
        archive = file.parent / "stats.npz"
        if not complete(root, job, smoke=smoke):
            raise ValueError(f"corrupt data in {file.parent}")
        if (
            cache.exists()
            and archive.exists()
            and json.loads(cache.read_text()).get("schema") == 2
            and json.loads(cache.read_text())["raw"] == meta["sha256"]
        ):
            row = json.loads(cache.read_text())
        else:
            row, out = reduce_run(file.parent, meta)
            row["raw"] = meta["sha256"]
            row["schema"] = 2
            np.savez_compressed(archive, **out)
            save(cache, row)
        rows.append(row)
    return rows


def pool(rows, key):
    """Equal-run estimate, with uncertainty floor from between-run scatter."""
    means = np.array([r[key + "_mean"] for r in rows])
    ses = np.array([r[key + "_se"] for r in rows])
    n = len(rows)
    if not n:
        raise ValueError("no usable repeats")
    return float(means.mean()), float(
        max(np.linalg.norm(ses) / n, means.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0)
    )


def draws(root, rows, key="Q_e"):
    mean, se = pool(rows, key)
    parts = []
    for row in rows:
        with np.load(root / "runs" / row["id"] / "stats.npz") as data:
            parts.append(data[key + "_boot"])
    y = np.mean(parts, axis=0)
    return mean + (y - y.mean()) * (se / max(y.std(), 1e-30))


def simultaneous(base, values, look=1):
    """Studentized max statistic. Spend 0.05/(k*(k+1)) at validation look k."""
    if np.any(np.abs(base) < 1.0) or not values:
        raise ValueError("invalid isolated-charge sample or missing boundary")
    delta = (np.asarray(values) - base) / np.abs(base)
    centers = np.array([(np.mean(v) - np.mean(base)) / abs(np.mean(base)) for v in values])
    errors = delta.std(axis=1, ddof=1)
    maxima = np.max(np.abs(delta - centers[:, None]) / np.maximum(errors[:, None], 1e-15), axis=0)
    alpha = 0.05 / (look * (look + 1))
    if alpha * len(base) < 5:
        raise ValueError("too few bootstrap samples for this many sequential looks")
    half = np.quantile(maxima, 1 - alpha) * errors
    return [
        (
            float(c - h),
            float(c + h),
            "inside" if abs(c) + h < 0.01 else "outside" if abs(c) - h > 0.01 else "uncertain",
        )
        for c, h in zip(centers, half)
    ]


def field_group(root, rows):
    data = []
    for r in rows:
        with np.load(root / "runs" / r["id"] / "stats.npz") as a:
            data.append((a["mean_V"], a["se_V"], a["rho_m"], a["z_m"], a["rays_V"]))
    if not data:
        raise ValueError("no matching control/maps")
    m, s, x, z, rays = zip(*data)
    if not all(np.array_equal(u, x[0]) and np.array_equal(v, z[0]) for u, v in zip(x, z)):
        raise ValueError("incompatible diagnostic axes")
    sem = np.linalg.norm(s, axis=0) / len(s)
    if len(m) > 1:
        sem = np.maximum(sem, np.std(m, axis=0, ddof=1) / np.sqrt(len(m)))
    return np.mean(m, axis=0), sem, x[0], z[0], np.mean(rays, axis=0)


def maps(root, rows):
    usable = [r for r in rows if r["scale"] == 1 and r["refine"] == 1 and r["role"] == "train"]
    controls = [r for r in usable if r["kind"] == "control"]
    if not controls:
        return
    bg, bs, x, z, rays = field_group(root, controls)
    for q in sorted({r["q_e"] for r in usable if r["kind"] == "fixed"}):
        group = [r for r in usable if r["kind"] == "fixed" and r["q_e"] == q]
        mean, se, xx, zz, halves = field_group(root, group)
        if not (np.array_equal(x, xx) and np.array_equal(z, zz)):
            raise ValueError("dust/control grid mismatch")
        yield dict(
            q_e=q,
            rho_m=x,
            z_m=z,
            phi_V=mean - bg,
            se_V=np.hypot(bs, se),
            control_se_V=bs,
            run_se_V=se,
            rays_V=halves - rays,
            drag_fN=pool(group, "F_fN"),
            warnings=any(r["warnings"] for r in controls + group),
        )


def write_table(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def report(root, smoke=False, write=True):
    rows = records(root, smoke)
    if not write:
        return rows
    target = root / "analysis"
    target.mkdir(exist_ok=True, parents=True)
    write_table(target / "runs.csv", rows)
    from target import config, first_batch

    cfg = config(root)
    initial = first_batch(cfg["q_e"]) if cfg else pilot()
    missing = [j["id"] for j in initial if not any(r["id"] == j["id"] for r in rows)]
    result = dict(
        smoke=smoke,
        missing=missing,
        runs=len(rows),
        compute_gpu_hours=sum(r["elapsed_s"] for r in rows) / 3600 if not smoke else None,
        review=[r["id"] for r in rows if r["warnings"]],
    )
    free = [r for r in rows if r["kind"] == "free" and r["role"] == "train"]
    if free:
        q, se = pool(free, "Q_e")
        result.update(
            Q0_e=q,
            SEM_e=se,
            relative_SEM=se / abs(q),
            between_SD_e=float(np.std([r["Q_e_mean"] for r in free], ddof=1))
            if len(free) > 1
            else None,
        )
        if q and not smoke and not cfg:
            result["estimated_extra_Q0_for_0p2_percent"] = max(
                0, int(np.ceil(len(free) * (se / abs(q) / 0.002) ** 2)) - len(free)
            )
    if cfg:
        result.update(
            fixed_reference_e=cfg["q_e"],
            reference_SE_e=cfg["se_e"],
            averaged_snapshots=cfg["averaged_snapshots"],
            errors_conditional_on_background=True,
        )
    drag = []
    for m in maps(root, rows):
        if cfg:
            drag.append(
                dict(
                    q_e=m["q_e"],
                    drag_fN=m["drag_fN"][0],
                    conditional_SE_fN=m["drag_fN"][1],
                    common_direct_bg_SE_fN=abs(m["q_e"]) * E * 1e15 * cfg["bg_center_SE_V_m"],
                )
            )
        np.savez_compressed(target / f"map_{m['q_e']:.8f}.npz", **m)
    if drag:
        write_table(target / "drag.csv", drag)
    write_table(target / "pairs.csv", [r for r in rows if r["kind"] == "pair"])
    save(target / "summary.json", result)
    print(json.dumps(result, indent=2))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path, nargs="?", default=HERE / "results")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    report(a.root, a.smoke)
