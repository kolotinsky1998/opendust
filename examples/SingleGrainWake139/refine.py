"""Budget-independent next-batch decisions. Never invokes Slurm."""
from collections import defaultdict
import json
import math
import numpy as np
from common import case, geometry, REF, CHARGE_LIMITS, save
from analyse import pool, draws, simultaneous, write_table

# Conservative working target before committing to a single fixed reference.
REFERENCE_SE = 0.002
ANGLES = np.linspace(0, np.pi, 9)
CHECK_ANGLES = ANGLES[::2]
MAX_LOOKS = 5


def polar(angle, mm):
    return max(0.0, math.sin(angle) * mm / 1000), math.cos(angle) * mm / 1000


def group_by(rows, names):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in names)].append(row)
    return grouped


def contrast(a, b, key):
    x, s = pool(a, key)
    y, t = pool(b, key)
    return abs(x - y) / max(math.hypot(s, t), 1e-20)


def next_fixed(rows, q0):
    groups = {k[0]: v for k, v in group_by(rows, ["q_e"]).items()}
    low, high = CHARGE_LIMITS
    ends = (min(low, math.floor(q0)), max(high, math.ceil(q0)))
    missing = [case("fixed", q=q) for q in ends if q not in groups]
    if missing:
        return missing, "Include Q0 in the sampled charge range."
    levels = sorted(groups)
    # Use fixed-run contrasts. The same empty control cancels in differences.
    keys = ["wake_mV", "side_mV"]
    candidates = []
    for a, b in zip(levels, levels[1:]):
        score = max(contrast(groups[a], groups[b], k) for k in keys)
        if score >= 4 and len(levels) < 15:
            candidates.append((score, case("fixed", q=(a + b) / 2)))
    if candidates:
        return [
            j for _, j in sorted(candidates, key=lambda p: -p[0])[: 15 - len(levels)]
        ], "Split resolved charge intervals."
    if len(levels) < 7:
        a, b = max(zip(levels, levels[1:]), key=lambda p: p[1] - p[0])
        # Estimate whether a midpoint could clear 2 SE before paying for it.
        if min(len(groups[a]), len(groups[b])) < 4:
            return [
                case("fixed", repeat=len(groups[q]), q=q) for q in (a, b) if len(groups[q]) < 4
            ], "Refine weak charge contrasts before splitting."
        return [], "Charge contrast too weak for a validated quintic fit; keep measured maps."
    return [], "Charge grid complete."


def propose(root, rows, commit=False, target=None):
    seen = {r["id"] for r in rows}

    def missing(js):
        return [j for j in js if j["id"] not in seen]

    if any(r["smoke"] for r in rows):
        raise ValueError("test output cannot drive refinement")
    if any(r.get("symmetry_z", 0) > 4 for r in rows):
        return [], "Review axial symmetry before averaging the potential maps."
    free = [r for r in rows if r["kind"] == "free" and r["role"] == "train"]
    q, se = pool(free, "Q_e")
    if q >= 0 or not 0 < se < abs(q):
        return [], "Invalid free charge or uncertainty. Review pilot."
    ref_file = root / "analysis" / "reference.json"
    if target:
        if abs(q - target["q_e"]) > 3 * math.hypot(se, target["se_e"]):
            return [], "Shared-background charge differs significantly from the frozen Q0. Review."
        q = target["q_e"]
    elif not ref_file.exists():
        n = len(free)
        goal = max(3, math.ceil(n * (se / (REFERENCE_SE * abs(q))) ** 2))
        if goal > n:
            return [
                case("free", i) for i in range(n, min(goal, n + 4))
            ], "Refine Q0 in small batches."
        if sum(r["Q_e_drift"] > 3 for r in free) > max(1, n // 5):
            return [], "Persistent drift of Q0: revisit equilibration."
        if commit:
            save(ref_file, dict(q_e=q, se_e=se, ids=sorted(r["id"] for r in free)))
    else:
        ref = json.loads(ref_file.read_text())
        if ref["ids"] != sorted(r["id"] for r in free) or abs(ref["q_e"] - q) > 1e-6:
            raise ValueError("changed reference, use a separate campaign")
        q = ref["q_e"]
    fixed = [r for r in rows if r["kind"] == "fixed" and r["role"] == "train"]
    control = [r for r in rows if r["kind"] == "control"]
    # Check numerical resolution and placement before any dense pair sweep.
    checks = [case("fixed", q=v, refine=2, role="dt") for v in CHARGE_LIMITS]
    checks += [
        case("solo", rho=r, z=z, role="position")
        for r, z in [(0.0, 0.003), (0.0, -0.003), (0.0015, 0.0)]
    ]
    checks += [case("free", role="volume", scale=1.15)]
    if missing(checks):
        return (
            missing(checks),
            "Check temporal resolution, translated isolated grains and cylinder size.",
        )
    for j in checks:
        sample = [r for r in rows if r["id"] == j["id"]]
        baseline = free if j["kind"] != "fixed" else [r for r in fixed if r["q_e"] == j["q_e"]]
        keys = ["Q_e"] if j["kind"] != "fixed" else ["F_fN", "wake_mV", "side_mV"]
        if any(contrast(sample, baseline, k) > 3 for k in keys):
            return [], "Numerical or position check failed: inspect " + j["id"]
    if any(r["wake_mV_drift"] > 3 for r in control) and len(control) < 2:
        return [case("control", repeat=1)], "Recheck control stationarity."
    if len(control) < 3 and pool(control, "wake_mV")[1] > 1.5 * np.median(
        [r["wake_mV_se"] for r in fixed]
    ):
        return [case("control", repeat=len(control))], "Control dominates map uncertainty."
    if target:
        from target import charge_levels

        jobs, msg = charge_levels(fixed)
    else:
        jobs, msg = next_fixed(fixed, q)
    pairs = [r for r in rows if r["kind"] == "pair"]
    if any(r["q_e"] != q for r in pairs):
        raise ValueError("mixed fixed reference charges")

    def point(a, d, role="train", repeat=0):
        r, z = polar(a, d)
        return case("pair", repeat, q, r, z, role)

    initial = [point(a, 1.5 if a != 0 else 3.0) for a in CHECK_ANGLES]
    initial += [point(a, 0.35) for a in CHECK_ANGLES]
    if jobs or missing(initial):
        return jobs + missing(initial), msg + " Probe the wake and transverse directions."
    if target:
        # Obtain useful close and chain-scale sections before spending the
        # remaining budget on high-precision tests of the far asymptote.
        sections = [
            point(a, d)
            for d in (0.05, 0.075, 0.11, 0.20, 0.65, 1.0)
            for a in (0.0, np.pi / 2, np.pi)
        ]
        if missing(sections):
            return missing(sections), "Resolve near-grain, transverse and axial profiles."
    # Independent outer rings. Never certify on the fitted/tapered surface.
    cert = root / "analysis" / "boundary.json"
    provisional = False
    if not cert.exists():
        from target import reference_samples

        base = reference_samples(root, free)
        state_file = root / "analysis" / "validation_state.json"
        state = (
            json.loads(state_file.read_text()) if state_file.exists() else dict(look=0, lower={})
        )
        accepted = []
        tests = []
        needs = []
        for index, a in enumerate(CHECK_ANGLES):
            d = state["lower"].get(str(index), 3.0 if index == 0 else 1.5)
            for look in range(1, 7):
                points = [point(a, d + k, role="boundary") for k in (0.0, 0.15)]
                try:
                    for j in points:
                        geometry(j)
                except ValueError:
                    return (
                        [],
                        "Boundary exceeds cylinder clearance. Review geometry and revalidate.",
                    )
                if missing(points):
                    needs.extend(missing(points))
                    break
                samples = [
                    [
                        r
                        for r in pairs
                        if r["role"] == "boundary"
                        and (r["rho_m"], r["z_m"]) == (j["rho_m"], j["z_m"])
                    ]
                    for j in points
                ]
                # Preliminary screening. Only a fresh, common validation set can certify.
                if any(
                    abs(pool(s, "Q_e")[0] - q) > abs(q) * 0.01 + 2 * pool(s, "Q_e")[1]
                    for s in samples
                ):
                    d += 0.30
                    continue
                accepted.append((a, d))
                break
        if needs:
            return needs, "Locate possible tails independently of the confirmation sample."
        if len(accepted) != len(CHECK_ANGLES):
            return [], "No supported far boundary within the tested range."
        targets = [point(a, d + k, role="confirm") for a, d in accepted for k in (0.0, 0.15)]
        if missing(targets):
            return missing(targets), "Confirm candidate boundary with independent trajectories."
        sample_sets = [
            [
                r
                for r in pairs
                if r["role"] == "confirm" and (r["rho_m"], r["z_m"]) == (j["rho_m"], j["z_m"])
            ]
            for j in targets
        ]
        # Do not spend a new look on a partial batch or duplicate data.
        pending = [job for job in state.get("pending", []) if job["id"] not in seen]
        # Older controllers saved a hypothetical sixth batch at the last look.
        # Recompute the same test on identical data, without spending more alpha.
        if pending and state["look"] < MAX_LOOKS:
            return pending, "Complete this look before retesting the boundary."
        ids = sorted(r["id"] for s in sample_sets for r in s)
        look = state["look"] + int(ids != state.get("ids"))
        if look > MAX_LOOKS:
            return [], "Boundary still uncertain after five looks. Review Q0 and interval widths."
        intervals = simultaneous(base, [draws(root, s) for s in sample_sets], look)
        state.update(look=look, ids=ids)
        for j, s, (lo, hi, flag) in zip(targets, sample_sets, intervals):
            tests.append(dict(rho_m=j["rho_m"], z_m=j["z_m"], low=lo, high=hi, status=flag))
            if (
                sum(r["Q_e_drift"] > 3 for r in s) * 2 >= len(s)
                or sum(r.get("Q_e_blocks", 10) for r in s) < 5
                or sum(r.get("Q_e_n_eff", 20) for r in s) < 10
                or pool(s, "Q_e")[1] <= 0
            ):
                tests[-1]["status"] = "uncertain"
            if tests[-1]["status"] == "uncertain":
                needs.append(case("pair", len(s), q, j["rho_m"], j["z_m"], "confirm"))
        if commit:
            write_table(root / "analysis" / "boundary_checks.csv", tests)
        further = []
        for i, (a, d) in enumerate(accepted):
            if any(t["status"] == "outside" for t in tests[2 * i : 2 * i + 2]):
                if look < MAX_LOOKS:
                    state["lower"][str(i)] = d + 0.30
                further.extend(point(a, d + k, role="boundary") for k in (0.30, 0.45))
        state["pending"] = [] if further or look >= MAX_LOOKS else needs
        if commit:
            save(state_file, state)
        if further:
            if look >= MAX_LOOKS:
                return [], "Boundary rejected at the last look. Review before extending."
            try:
                for j in further:
                    geometry(j)
            except ValueError:
                return [], "Boundary exceeds cylinder clearance. Review and enlarge geometry."
            return missing(further), "Extend the independently rejected directions."
        if needs:
            if look < MAX_LOOKS:
                return needs, "Resolve uncertain boundary points; never assume a zero residual."
            if not target:
                return [], "Five inconclusive looks: retain uncertainty and review precision."
            provisional = True
        if commit:
            save(
                cert if not provisional else cert.with_name("interior_domain.json"),
                dict(
                    boundary_confirmed=not provisional,
                    q_e=q,
                    angles_rad=[float(a) for a, d in accepted],
                    inner_m=[d / 1000 for a, d in accepted],
                    taper_m=0.00015,
                    tests=tests,
                ),
            )
    else:
        saved = json.loads(cert.read_text())
        accepted = list(zip(saved["angles_rad"], np.array(saved["inner_m"]) * 1000))
    note = "Unconfirmed 1% boundary. Interior only. " if provisional else ""
    # Several one-sided rings constrain curvature near the exclusion disk.
    def limit(a):
        return np.interp(a, *zip(*accepted))

    grid = [
        point(a, d)
        for d in (0.05, 0.075, 0.11, 0.20, 0.35, 0.65, 1.0, 1.4, 1.9, 2.5)
        for a in ANGLES
        if d < limit(a)
    ]
    if missing(grid):
        return missing(grid), note + "Sample the interior, including one-sided rings at 50 um."
    train = [r for r in pairs if r["role"] == "train"]
    groups = group_by(train, ["rho_m", "z_m"])
    additions = []
    for a in ANGLES:
        knots = sorted(
            (math.hypot(r, z), s)
            for (r, z), s in groups.items()
            if abs(math.atan2(r, z) - a) < 1e-6
        )
        for (u, s), (v, h) in zip(knots, knots[1:]):
            if v - u > 20e-6 and contrast(s, h, "Q_e") >= 4:
                additions.append(point(a, 500 * (u + v)))
    if missing(additions):
        return missing(additions), note + "Add midpoints in strongly resolved charge gradients."
    holdout = [
        point(a, d, "test") for a in (ANGLES[1:] + ANGLES[:-1]) / 2 for d in (0.0625, 0.29, 0.88)
    ]
    levels = sorted(set(r["q_e"] for r in fixed))
    if len(levels) >= 7:
        holdout += [
            case("fixed", q=(levels[i] + levels[i + 1]) / 2, role="test")
            for i in (1, len(levels) - 3)
        ]
    if missing(holdout):
        return missing(holdout), note + "Independent spatial and charge-level checks."
    if provisional:
        return (
            [],
            "Interior sampling complete. The 1% boundary remains unconfirmed. No extrapolation.",
        )
    return (
        [],
        "Sampling complete. Review held-out errors and derivatives before using the models. " + msg,
    )
