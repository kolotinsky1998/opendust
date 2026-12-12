"""Force and velocity response in SI units, following force_matrix.tex."""
import csv

import numpy as np
from scipy.constants import Boltzmann
from scipy.linalg import block_diag, expm, solve_continuous_lyapunov


def field(r, trap):
    e = -trap["kappa_V_m2"] * r
    z = r[..., 2] - trap["z_star_m"]
    e[..., 2] = trap["E0_V_m"] + z * (trap["E1_V_m2"] + z * trap["E2_V_m3"])
    return e


def matrices(r, forces):
    h = np.ptp(r[0, :, 2]) / 21
    dx, dz = np.split((forces[1:] - forces[0]) / h, 2)
    dy = dx[..., [1, 0, 2]] * [-1, 1, 1]
    forward = np.stack([dx, dy, dz], axis=1).reshape(24, 24).T
    transverse = dx[..., 0].T
    vertical = dz[..., 2].T
    signed = block_diag(transverse, transverse, vertical)
    # Each +x run excites the bonds on either side. Retain the full
    # recurrence and closure diagnostic as well as the restricted model.
    even = dx[..., 2].T
    bonds = np.zeros((8, 7))
    bonds[:, 0] = even[:, 0]
    for j in range(1, 7):
        bonds[:, j] = even[:, j] - bonds[:, j-1]
    i, b = np.indices(bonds.shape)
    restricted = np.where((i == b+1) | (i == b+2), bonds, 0)
    incidence = np.eye(8)[:-1] + np.eye(8)[1:]
    return dict(forward_N_m=forward, signed_axes_N_m=signed, B_N_m=restricted,
                unrestricted_B_N_m=bonds, closure_N_m=even[:, 7]-bonds[:, 6],
                even_residual_N_m=even-restricted @ incidence)


def drift(d, gamma):
    eye = np.eye(len(d))
    return np.block([[np.zeros_like(d), eye], [-d, -gamma * eye]])


def separation_psd(a, s0, dt_s, samples, segment, seed):
    # Exact discrete transition of the linear Langevin system. Draw from
    # the stationary distribution so no transient enters the record.
    n = len(a) // 2
    q = np.diag([0.] * n + [s0] * n)
    cov = solve_continuous_lyapunov(a, -q)
    step = expm(a * dt_s)
    noise = np.linalg.cholesky(cov - step @ cov @ step.T)
    rng = np.random.default_rng(seed)
    state = np.linalg.cholesky(cov) @ rng.normal(size=(2*n, 2))
    distance = np.empty((samples, n-1))
    for k in range(samples):
        state = step @ state + noise @ rng.normal(size=(2*n, 2))
        distance[k] = np.linalg.norm(np.diff(state[:n], axis=0), axis=1)
    distance -= distance.mean(0)
    window = np.hanning(segment)
    transforms = np.array([
        np.fft.rfft(distance[j:j+segment] * window[:, None], axis=0)
        for j in range(0, samples-segment+1, segment//2)
    ])
    cross = np.einsum("lki,lkj->kij", transforms, transforms.conj())
    return cross * dt_s / (len(transforms) * (window @ window))


def growth_rates(matrices, mass, gamma):
    d = -matrices["signed_axes_N_m"] / mass
    return {axis: float(np.linalg.eigvals(drift(block, gamma)).real.max())
            for axis, block in [("xy", d[:8, :8]), ("z", d[16:, 16:])]}


def spectra(matrices, mass, params):
    gamma = params["gamma_s"]
    s0 = 2 * gamma * Boltzmann * params["neutral_temperature_K"] / mass
    d = -matrices["signed_axes_N_m"] / mass
    dx, dz = d[:8, :8], d[16:, 16:]
    for axis, growth in growth_rates(matrices, mass, gamma).items():
        if growth >= 0:
            raise ValueError(f"Unstable {axis} dynamics (max Re = {growth:g}/s). "
                             "Stationary spectra undefined. Inspect matrices and force errors.")
    options = params["spectra"]
    sa = separation_psd(drift(dx, gamma), s0, **options)
    omega = 2*np.pi*np.fft.rfftfreq(options["segment"], options["dt_s"])
    k = matrices["B_N_m"] / mass
    eye = np.eye(8)
    shift = (-omega**2 + 1j*gamma*omega)[:, None, None] * eye

    def velocity(block, forcing):
        response = np.linalg.inv(block + shift)
        su = response @ forcing @ response.conj().swapaxes(-1, -2)
        return omega[:, None]**2 * su.diagonal(axis1=1, axis2=2).real

    x = velocity(dx, s0*eye)
    z = velocity(dz, s0*eye + k @ sa @ k.T)
    g = np.stack([x, x, z], axis=-1)
    return dict(omega_s=omega, frequency_Hz=omega/(2*np.pi), G=g,
                G_normalized=g*(gamma**2/s0), S_a=sa, S0=s0)


def plot_and_save(out, spec):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    np.savez_compressed(out / "spectra.npz", **spec)
    labels = [f"{axis}{i}" for i in range(1, 9) for axis in "xyz"]
    values = [spec[key].reshape(len(spec["omega_s"]), 24) for key in ("G", "G_normalized")]
    header = ["omega_s", "frequency_Hz"] + [p+s for p in ("G_", "Gstar_") for s in labels]
    np.savetxt(out / "spectra.csv", np.column_stack([spec["omega_s"], spec["frequency_Hz"],
                                                    *values]),
               delimiter=",", header=",".join(header), comments="")
    fig, axes = plt.subplots(4, 2, figsize=(11, 12), sharex=True, layout="constrained")
    for i, ax in enumerate(axes.flat):
        for j, (label, style) in enumerate(zip("xyz", ["-", "--", "-"])):
            ax.plot(spec["omega_s"][1:], spec["G_normalized"][1:, i, j],
                    style, label=label, lw=2.6 if j == 0 else 1.4)
        ax.set_title(f"Частица {i+1}", loc="left")
        ax.grid(alpha=.2)
        ax.set_ylim(bottom=0)
    axes[0, 0].legend()
    fig.supxlabel(r"$\omega$ (рад/с)")
    fig.supylabel(r"$G_V^*$")
    fig.savefig(out / "spectra.png", dpi=180)
    plt.close(fig)


def analyze(cfg, r, fields, ref, paths):
    import simulation as sim

    out = cfg.output_dir
    e = field(r, fields["trap"])
    weight = cfg.dust_mass_kg * cfg.gravity_m_s2
    forces = np.empty_like(r)
    rows = []
    for i, path in enumerate(paths):
        meta, data = sim.read_stage(path)
        if (meta["status"] != "complete" or (i and meta["parent"] != ref["fingerprint"])
                or any(meta[key] != ref[key] for key in
                       ("config", "field", "mach", "experimental_sha256", "radius_m", "height_m"))
                or not np.array_equal(data["laboratory_positions_m"], r[i])):
            raise ValueError(f"Incompatible run {i}")
        start = meta["burn_in_step"]
        p = data["nonexternal_force_history_N"][start:]
        q = data["charge_history_C"][start:]
        total = p + q[..., None] * e[i] + [0., 0., weight]
        if not np.isfinite(total).all():
            raise ValueError(f"Non-finite forces in run {i}")
        # Combine histories before estimating uncertainty, preserving covariance.
        ps, fs = [sim.grid_workflow.correlated_summary(v, meta["dt_s"]) for v in (p, total)]
        forces[i] = fs["mean"]
        for j in range(8):
            rows.append([i, j+1, *r[i, j], data["mean_charge_C"][j], data["sem_charge_C"][j],
                         *ps["mean"][j], *ps["sem"][j], *fs["mean"][j], *fs["sem"][j],
                         int(meta["stationarity_warning"] or fs["stationarity_warning"][j].any())])
    with (out / "forces.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["run", "particle", "x_m", "y_m", "z_m", "q_C", "sem_q_C"]
                        + [f"{name}_{a}_N" for name in ("P", "sem_P", "F", "sem_F") for a in "xyz"]
                        + ["stationarity_warning"])
        writer.writerows(rows)
    result = matrices(r, forces)
    np.savez_compressed(out / "matrices.npz", **result)
    for name, array in result.items():
        np.savetxt(out / f"{name}.csv", array, delimiter=",")
    rates = growth_rates(result, cfg.dust_mass_kg, fields["parameters"]["gamma_s"])
    sim.atomic_write_json(out / "stability.json", dict(
        max_growth_per_s=rates, stable=max(rates.values()) < 0,
        reference_Fz_N=forces[0, :, 2].tolist(),
        reference_rms_Fz_over_mg=float(np.sqrt(np.mean(forces[0, :, 2]**2))/weight),
        max_abs_closure_N_m=float(np.max(np.abs(result["closure_N_m"])))))
    plot_and_save(out, spectra(result, cfg.dust_mass_kg, fields["parameters"]))
