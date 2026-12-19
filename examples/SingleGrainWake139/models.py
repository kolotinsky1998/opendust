"""Portable quintic tensor splines. Physical arguments: metres and coulombs."""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.interpolate import BSpline, CubicSpline
from scipy.linalg import solve

from common import REF, MIN_R, E, K

DEG = 5


def knots(lo, hi, n, focus=False):
    u = np.linspace(0, 1, n - DEG + 1)[1:-1]
    inside = lo + (hi - lo) * u
    if focus:
        # Concentrate the inner knots close to the grain.
        L = 0.00015
        inside = L * np.sinh(np.arcsinh(lo / L) + (np.arcsinh(hi / L) - np.arcsinh(lo / L)) * u)
    return np.r_[[lo] * 6, inside, [hi] * 6]


def basis(x, k, order=0):
    # Tying the first two coefficients enforces d/drho = 0 on the axis.
    co = np.eye(len(k) - 6)
    if k[0] == 0:
        co = co[:, 1:]
        co[0, 0] = 1.0
    return BSpline(k, co, DEG, extrapolate=False)(x, nu=order)


def operator(A, s, shape, lam):
    """Linear penalized estimator with third differences in each direction."""
    w = 1 / np.maximum(s / np.maximum(np.median(s), 1.0e-40), 0.05)
    G = (A * w[:, None]).T
    H = G @ G.T
    for axis, n in enumerate(shape):
        D = np.diff(np.eye(n), n=3, axis=0)
        L = np.kron(
            np.eye(int(np.prod(shape[:axis]))), np.kron(D, np.eye(int(np.prod(shape[axis + 1 :]))))
        )
        H += lam * (L.T @ L)
    return solve(H + 1.0e-10 * np.eye(H.shape[0]), G * w, assume_a="pos")


def choose(A, y, s, shape, groups):
    """Hold out complete groups, prefer the smoothest fit within one SE."""
    responses = np.reshape(y, (len(A), -1))
    levels = np.unique(groups)
    scores = []
    grid = np.logspace(-6, 2, 9)
    for lam in grid:
        err = []
        for g in levels:
            test = groups == g
            W = operator(A[~test], s[~test], shape, lam)
            e = (A[test] @ (W @ responses[~test]) - responses[test]) / np.maximum(
                s[test, None], 1e-40
            )
            err.append(np.mean(e ** 2))
        scores.append(err)
    avg = np.mean(scores, axis=1)
    best = np.argmin(avg)
    threshold = avg[best] + np.std(scores[best]) / np.sqrt(len(levels))
    index = np.flatnonzero(avg <= threshold)[-1]
    return operator(A, s, shape, grid[index]), grid[index], avg[index]


def fit_pair(rho, z, delta, sem):
    kr = knots(0.0, max(rho), 9, True)
    kz = knots(min(z), max(z), 11, True)
    B, C = basis(rho, kr), basis(z, kz)
    shape = (B.shape[1], C.shape[1])
    A = np.einsum("ij,ik->ijk", B, C).reshape(len(B), -1)
    groups = np.round(np.arctan2(rho, z), 4)
    W, lam, loss = choose(A, delta, sem, shape, groups)
    return dict(kr=kr, kz=kz, c=(W @ delta).reshape(shape), penalty=lam, cv=loss), W


def fit_single(rho, z, charge, phi, err, force, ferr):
    if len(np.unique(charge)) < 7:
        raise ValueError("need >=7 levels for grouped validation of quintic fits")
    kq = knots(min(charge), max(charge), min(10, len(charge) - 1))
    kr = knots(0.0, max(rho), min(21, len(rho)), True)
    kz = knots(min(z), max(z), min(33, len(z)), True)
    X, Z, Q = basis(rho, kr), basis(z, kz), basis(charge, kq)

    def smooth(A, y, s, groups):
        return choose(A, y, s, (A.shape[1],), groups)

    Wf, lf, ef = smooth(Q, force, ferr, np.arange(len(Q)))
    Wq, lq, eq = smooth(Q, phi[:, ::4, ::3], np.median(err, axis=(1, 2)), np.arange(len(Q)))
    Wx, lx, ex = smooth(
        X, phi[:, ::5, :].transpose(2, 0, 1), np.median(err, axis=(0, 1)), np.arange(len(X)) % 5
    )
    Wz, lz, ez = smooth(
        Z, phi[:, :, ::4].transpose(1, 0, 2), np.median(err, axis=(0, 2)), np.arange(len(Z)) % 5
    )
    c = np.einsum("iq,jz,kr,qzr->kji", Wq, Wz, Wx, phi, optimize=True)
    return (
        dict(
            kr=kr,
            kz=kz,
            kq=kq,
            c=c,
            force=Wf @ force,
            penalty=[lx, lz, lq, lf],
            cv=[ex, ez, eq, ef],
        ),
        (Wx, Wz, Wq, Wf),
    )


def fade(u):
    """Value and first two derivatives of a compact C2 cutoff."""
    x = np.clip(u, 0.0, 1.0)
    return (
        1.0 - x ** 3 * (10.0 - 15.0 * x + 6.0 * x ** 2),
        -30 * x * x * (1.0 - x) ** 2,
        -60 * x * (1.0 - x) * (1.0 - 2.0 * x),
    )


def cutoff(r, z, d, pair):
    if pair:
        radius = np.hypot(r, z)
        theta = np.arctan2(r, z)
        if not bool(d.get("boundary_confirmed", True)):
            # A sampling envelope, not a physical taper. Mask all derivatives too.
            inside = radius <= np.interp(theta, d["angles"], d["limits"]) + 1e-12
            inside &= (r <= d["kr"][-1]) & (z >= d["kz"][0]) & (z <= d["kz"][-1])
            return (np.where(inside, 1.0, np.nan),) + (0.0,) * 5
        limit = CubicSpline(d["angles"], d["limits"], bc_type="clamped")
        h = d["width"]
        t = (radius - limit(theta)) / h
        a, b, c = fade(t)
        er, ez = r / radius, z / radius
        dr, dz = ez / radius, -er / radius
        p, s = limit(theta, 1), limit(theta, 2)
        tr, tz = (er - p * dr) / h, (ez - p * dz) / h
        rr = (ez ** 2 / radius - s * dr ** 2 + 2 * p * er * ez / radius ** 2) / h
        zz = (er ** 2 / radius - s * dz ** 2 - 2 * p * er * ez / radius ** 2) / h
        rz = (-er * ez / radius - s * dr * dz - p * (er ** 2 - ez ** 2) / radius ** 2) / h
        return a, b * tr, b * tz, c * tr ** 2 + b * rr, c * tr * tz + b * rz, c * tz ** 2 + b * zz
    R, Z = d["kr"][-1], d["kz"][-1]
    a, b, c = fade((r / R - 0.85) / 0.15)
    u, v, w = fade((np.abs(z) / Z - 0.85) / 0.15)
    b, c = b / (0.15 * R), c / (0.15 * R) ** 2
    v, w = v * np.sign(z) / (0.15 * Z), w / (0.15 * Z) ** 2
    return a * u, b * u, a * v, c * u, b * v, a * w


class Model:
    """Outputs in SI. Derivatives are with respect to (rho,z) at fixed Q."""

    def __init__(self, folder):
        folder = Path(folder)
        self.tables = {}
        for name in ("pair", "wake"):
            if (folder / (name + ".npz")).exists():
                with np.load(folder / (name + ".npz")) as f:
                    self.tables[name] = dict(f)
                receipt = folder / (name + ".review.json")
                if receipt.is_file():
                    info = json.loads(receipt.read_text())
                    self.tables[name]["verified"] = (
                        info.get("sha256")
                        == hashlib.sha256((folder / (name + ".npz")).read_bytes()).hexdigest()
                    )

    @staticmethod
    def _q(d, q, n=0):
        if np.any((q < d["kq"][0]) | (q > d["kq"][-1])):
            raise ValueError("charge outside measured range")
        return basis(q, d["kq"], n)

    def drag(self, q, derivative=0, *, allow_unverified=False):
        d = self.tables["wake"]
        if not allow_unverified and not bool(d["verified"]):
            raise ValueError("drag fit provisional: check validation")
        return self._q(d, np.asarray(q), derivative) @ d["force"]

    def evaluate(self, rho, z, q=None, *, total=False, derivatives=False, allow_unverified=False):
        pair = q is None
        d = self.tables["pair" if pair else "wake"]
        if not allow_unverified and not bool(d["verified"]):
            raise ValueError("model provisional: consult validation and domain masks")
        if pair and total:
            raise ValueError("total potential needs the source charge")
        r, z = np.broadcast_arrays(np.asarray(rho, float), np.asarray(z, float))
        if not pair:
            r, z, q = np.broadcast_arrays(r, z, np.asarray(q, float))
        radius = np.hypot(r, z)
        if np.any(r < 0) or np.any(
            radius < (MIN_R - 1e-12 if pair else REF["dust_diameter_m"] / 2 - 1e-14)
        ):
            raise ValueError("inside excluded region or negative rho")
        w, wr, wz, wrr, wrz, wzz = cutoff(r, z, d, pair)
        rc = np.minimum(r, d["kr"][-1])
        zc = np.clip(z, d["kz"][0], d["kz"][-1])
        if np.any((w > 1e-10) & ((r > rc) | (z != zc))) and not allow_unverified:
            raise ValueError("unsupported spline location")
        Q = None if pair else self._q(d, q)

        def partial(i, j):
            B, C = basis(rc, d["kr"], i), basis(zc, d["kz"], j)
            if pair:
                return np.einsum("...i,...j,ij->...", B, C, d["c"], optimize=True)
            return np.einsum("...i,...j,...k,ijk->...", B, C, Q, d["c"], optimize=True)

        f = partial(0, 0)
        k = K * q if total else 0.0
        value = w * f + (d["q0"] if pair else k / radius)
        if not derivatives:
            return value
        fr, fz = partial(1, 0), partial(0, 1)
        grad = np.stack(
            (w * fr + wr * f - k * r / radius ** 3, w * fz + wz * f - k * z / radius ** 3), axis=-1
        )
        rr = w * partial(2, 0) + 2 * wr * fr + wrr * f + k * (3 * r * r - radius ** 2) / radius ** 5
        rz = w * partial(1, 1) + wr * fz + wz * fr + wrz * f + 3 * k * r * z / radius ** 5
        zz = w * partial(0, 2) + 2 * wz * fz + wzz * f + k * (3 * z * z - radius ** 2) / radius ** 5
        return value, grad, np.stack((np.stack((rr, rz), -1), np.stack((rz, zz), -1)), -2)

    def gradient_xyz(self, x, y, z, q=None, **kwargs):
        """Cartesian value, gradient and Hessian with the exact on-axis limit."""
        x, y, z = np.broadcast_arrays(x, y, z)
        rho = np.hypot(x, y)
        value, g, h = self.evaluate(rho, z, q, derivatives=True, **kwargs)
        r = np.where(rho == 0, 1.0, rho)
        c, s = np.where(rho == 0, 1.0, x / r), y / r
        t = np.where(rho == 0, h[..., 0, 0], g[..., 0] / r)
        rr, rz = h[..., 0, 0], h[..., 0, 1]
        grad = np.stack((g[..., 0] * c, g[..., 0] * s, g[..., 1]), -1)
        hxx, hxy, hyy = rr * c * c + t * s * s, (rr - t) * s * c, rr * s * s + t * c * c
        hess = np.stack(
            [
                np.stack(a, -1)
                for a in ((hxx, hxy, c * rz), (hxy, hyy, s * rz), (c * rz, s * rz, h[..., 1, 1]))
            ],
            -2,
        )
        return value, grad, hess

    def xyz(self, x, y, z, q=None, **kwargs):
        return self.evaluate(np.hypot(x, y), z, q, **kwargs)
