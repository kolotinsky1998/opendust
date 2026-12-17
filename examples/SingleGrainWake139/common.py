"""Portable experiment specifications. No JAX dependency for planning and analysis."""
from pathlib import Path
import hashlib
import json
import math
import os

HERE = Path(__file__).resolve().parent
REF = json.loads((HERE / "reference139.json").read_text())
E = 1.602176634e-19
K = 8.9875517923e9
MIN_R = 50e-6
CHARGE_LIMITS = (-4650.0, -3925.0)
VERSION = 1


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def case(kind, repeat=0, q=None, rho=0.0, z=0.0, role="train", scale=1.0, refine=1):
    if kind not in ("free", "control", "fixed", "pair", "solo"):
        raise ValueError(kind)
    if kind in ("fixed", "pair") and (q is None or q >= 0):
        raise ValueError("negative charge in units of e required")
    if kind == "pair" and math.hypot(rho, z) < MIN_R - 1e-12:
        raise ValueError("pair separation < 50 um")
    if rho < 0 or scale < 1 or refine not in (1, 2) or repeat < 0:
        raise ValueError("invalid coordinates or resolution")
    spec = dict(
        kind=kind,
        repeat=repeat,
        q_e=None if q is None else float(q),
        rho_m=round(float(rho), 12),
        z_m=round(float(z), 12),
        role=role,
        scale=float(scale),
        refine=refine,
        version=VERSION,
        reference=digest(REF),
    )
    token = digest(spec)
    return dict(spec, id=kind + "_" + token[:14], seed=int(token[:8], 16) % (2 ** 31 - 1))


def pilot():
    return (
        [case("free", i) for i in range(3)]
        + [case("control")]
        + [case("fixed", q=q) for q in CHARGE_LIMITS]
    )


def geometry(job):
    # Centre the pair, so that both grains retain a buffer from the end caps.
    r, z = job["rho_m"], job["z_m"]
    at = (r / 2, 0.0, z / 2)
    origin = (0.0, 0.0, 0.0)
    q = job["q_e"]
    grains = {
        "control": [],
        "free": [(origin, None)],
        "fixed": [(origin, q)],
        "solo": [(at, None)],
        "pair": [(tuple(-x for x in at), q), (at, None)],
    }[job["kind"]]
    radius, height = (REF[k] * job["scale"] for k in ("radius_m", "height_m"))
    if grains and (
        r / 2 > radius - 0.5 * REF["screening_length_m"]
        or abs(z) / 2 > height / 2 - 0.5 * REF["screening_length_m"]
    ):
        raise ValueError("insufficient boundary clearance; enlarge and revalidate domain")
    count = math.ceil(REF["particle_count"] * job["scale"] ** 3 / 256) * 256
    return radius, height, count, grains


def complete(root, job, *, smoke=False):
    path = Path(root) / "runs" / job["id"]
    try:
        info = json.loads((path / "done.json").read_text())
        data = path / "raw.npz"
        return (
            info["smoke"] == smoke
            and info["job"] == job
            and info["bytes"] == data.stat().st_size
            and info["sha256"] == hashlib.sha256(data.read_bytes()).hexdigest()
        )
    except (OSError, ValueError, KeyError):
        return False
