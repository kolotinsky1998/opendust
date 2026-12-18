"""Freeze a production campaign from measured isolated grains, without rerunning the pilot."""
import hashlib
import json
from pathlib import Path

import numpy as np

from common import REF, CHARGE_LIMITS, case, digest, pilot, save


def first_batch(q0):
    # Pilot contrast 6.8 SE across 725 e => ~2.27 SE per third, if locally linear.
    levels = np.linspace(min(q0, CHARGE_LIMITS[0]), max(q0, CHARGE_LIMITS[1]), 4)
    offsets_mm = [(0, 0.35), (0, -0.35), (0.35, 0), (0, 0.15), (0, 0.70)]
    return (
        [case("control")]
        + [case("fixed", q=q) for q in levels]
        + [case("free", j) for j in range(2)]
        + [case("pair", q=q0, rho=r / 1000, z=z / 1000) for r, z in offsets_mm]
    )


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def config(root):
    path = Path(root) / "target.json"
    return json.loads(path.read_text()) if path.exists() else None


def make_background(source, rows):
    """Average independent compensating potentials BEFORE differentiation.

    The control and both endpoint calculations reuse the same preparation.
    Never count it three times. The interacting control remains a separate run.
    """
    from dataclasses import replace
    from opendust_jax.presheath import load_presheath_background

    sources = {}
    info = []
    reference = None
    arrays = ("potential_V", "ion_potential_V", "density_m3", "axial_flux_m2_s")
    for row in sorted(rows, key=lambda r: r["id"]):
        if (
            row["role"] != "train"
            or row["scale"] != 1
            or row["refine"] != 1
            or row["kind"] not in ("free", "control", "fixed")
        ):
            continue
        folder = source / "runs" / row["id"]
        meta = json.loads((folder / "done.json").read_text())
        fp = meta["background"]
        if fp in sources:
            continue
        bg = load_presheath_background(folder / "presheath_background.npz")
        m = bg.metadata
        eq = m["equilibration"]
        sim = m["simulation"]
        if (
            bg.fingerprint != fp
            or sim["seed"] != meta["prep_seed"]
            or any(sim[k] != REF[k] for k in ("radius_m", "height_m", "particle_count", "dt_s"))
            or any(eq[k] != v for k, v in REF["background"].items())
        ):
            raise ValueError("incompatible preparation: " + row["id"])
        if any(not np.isfinite(getattr(bg, k)).all() for k in arrays):
            raise ValueError("invalid preparation values")
        if reference is not None:
            for key in (
                "plasma",
                "softening_m",
                "cross_section_sha256",
                "boundary_model",
                "collision_subcycling",
            ):
                if m[key] != reference.metadata[key]:
                    raise ValueError("background mismatch: " + key)
            if not (
                np.array_equal(bg.r_m, reference.r_m) and np.array_equal(bg.z_m, reference.z_m)
            ):
                raise ValueError("incompatible background axes")
        if any(i["seed"] == meta["prep_seed"] for i in info):
            raise ValueError("duplicate background seed")
        reference = bg
        sources[fp] = bg
        gradient = bg.potential_and_gradient(np.zeros((1, 3), np.float32))[1]
        info.append(
            dict(
                fingerprint=fp,
                seed=meta["prep_seed"],
                run=row["id"],
                Ez_center_V_m=-float(gradient[0, 2]),
            )
        )
    if len(info) < 2:
        raise ValueError("need independent preparations")
    values = {k: np.mean([getattr(bg, k) for bg in sources.values()], axis=0) for k in arrays}
    key = digest([sorted(sources), hashlib.sha256(values["potential_V"].tobytes()).hexdigest()])[
        :24
    ]
    meta = dict(
        reference.metadata,
        ensemble=info,
        averaged_snapshots=len(info) * REF["background"]["averaging_blocks"],
    )
    meta["simulation"] = dict(meta["simulation"], seed=None)
    meta["equilibration"] = dict(meta["equilibration"], output_prefix="shared")
    # replace() drops the device arrays cached on the original single preparation.
    return replace(
        reference,
        **values,
        metadata=meta,
        fingerprint=key,
        convergence_history=np.concatenate([b.convergence_history for b in sources.values()])
    )


def initialize(root, source, commit):
    from analyse import records, pool, draws
    from common import complete
    from opendust_jax.presheath import save_presheath_background

    root, source = Path(root), Path(source)
    if root.resolve() == source.resolve():
        raise ValueError("keep production separate from pilot")
    saved = config(root)
    if saved:
        if (
            saved["reference"] != digest(REF)
            or sha(root / "shared_background.npz") != saved["background_sha256"]
            or sha(root / "q0_boot.npy") != saved["bootstrap_sha256"]
        ):
            raise ValueError("modified production inputs; restore before resuming")
        return saved
    if any((root / "runs").glob("*")) or any((root / "batches").glob("*")):
        raise ValueError("nonempty output without target.json")
    if not all(complete(source, j) for j in pilot()):
        raise ValueError("incomplete source pilot")
    rows = records(source)
    free = [r for r in rows if r["kind"] == "free" and r["role"] == "train"]
    q, se = pool(free, "Q_e")
    if q >= 0 or not 0 < se < abs(q) or any(r["Q_e_drift"] > 3 for r in free):
        raise ValueError("review isolated charge before freezing it")
    bg = make_background(source, rows)
    cfg = dict(
        reference=digest(REF),
        q_e=q,
        se_e=se,
        ids=sorted(r["id"] for r in free),
        background=bg.fingerprint,
        sources=bg.metadata["ensemble"],
        averaged_snapshots=bg.metadata["averaged_snapshots"],
    )
    # This is a common systematic component, not independent per charge level.
    fields = np.array([s["Ez_center_V_m"] for s in cfg["sources"]])
    cfg.update(
        bg_center_V_m=float(fields.mean()),
        bg_center_SE_V_m=float(fields.std(ddof=1) / np.sqrt(len(fields))),
    )
    if commit:
        root.mkdir(parents=True, exist_ok=True)
        path, _ = save_presheath_background(bg, root / "shared")
        np.save(root / "q0_boot.npy", draws(source, free))
        cfg.update(background_sha256=sha(path), bootstrap_sha256=sha(root / "q0_boot.npy"))
        save(root / "target.json", cfg)
    return cfg


def bind(job, cfg):
    # Keep logical IDs for the scheduler. Use distinct random streams and an
    # immutable target-specific signature inside each isolated campaign.
    seed = int(digest([job["id"], cfg["background"], cfg["q_e"]])[:8], 16) % (2 ** 31 - 1)
    return dict(job, seed=seed, target_background=cfg["background"])


def next_batch(root, rows, cfg, commit=False):
    from refine import propose

    seen = {r["id"] for r in rows}
    missing = [j for j in first_batch(cfg["q_e"]) if j["id"] not in seen]
    if missing:
        jobs, note = missing, "Production: ion wake, ion drag, control, isolated charges and pairs."
    else:
        jobs, note = propose(root, rows, commit=commit, target=cfg)
    return [bind(j, cfg) for j in jobs], note


def reference_samples(root, free):
    """The solitary charge for the far-field test is frozen, including its SE."""
    cfg = config(root)
    if cfg:
        file = Path(root) / "q0_boot.npy"
        if sha(file) != cfg["bootstrap_sha256"]:
            raise ValueError("modified reference bootstrap")
        return np.load(file, allow_pickle=False)
    from analyse import draws

    return draws(root, free)


def charge_levels(rows):
    """Test neighbouring charge levels on their actual errors before adding knots."""
    from refine import contrast, group_by

    groups = {key[0]: v for key, v in group_by(rows, ["q_e"]).items()}
    levels = sorted(groups)
    repeats = set()
    insert = []
    # Shared no-dust control cancels from differences; do not count its SE twice.
    weak = []
    for a, b in zip(levels, levels[1:]):
        score = max(contrast(groups[a], groups[b], k) for k in ("wake_mV", "side_mV"))
        if score < 2:
            weak.append((a, b))
        elif score >= 4:
            insert.append((score, (a + b) / 2))
    if len(levels) < 7 and not insert:
        # Increase precision on the widest unsplit intervals. Do not keep
        # adding unresolved charge levels to satisfy a spline's rank requirement.
        width = max(np.diff(levels))
        weak.extend((a, b) for a, b in zip(levels, levels[1:]) if b - a > 0.99 * width)
    for a, b in weak:
        for q in (a, b):
            if len(groups[q]) < 6:
                repeats.add(q)
    jobs = [case("fixed", repeat=len(groups[q]), q=q) for q in sorted(repeats)]
    jobs += [case("fixed", q=q) for _, q in sorted(insert, reverse=True)[: max(0, 7 - len(levels))]]
    return (
        jobs,
        "Refining fixed charges at 2 SE."
        if jobs
        else "Charge grid reached its precision or repeat limit.",
    )
