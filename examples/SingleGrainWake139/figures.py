"""Plot only measured cases; never draw an interpolant from the two pilot endpoints."""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import E, K, REF, MIN_R
from analyse import pool

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "lines.linewidth": 1.4,
        "axes.titlelocation": "left",
    }
)
BLUE, ORANGE = "#17678b", "#bd5416"


def emit(root, fig, name):
    folder = root / "figures"
    folder.mkdir(exist_ok=True)
    if root.name == "smoke_only":
        fig.suptitle("CPU smoke test · not physical data")
    for suffix in ("pdf", "png"):
        fig.savefig(folder / (name + "." + suffix), dpi=220, bbox_inches="tight")
    plt.close(fig)


def panel(fig, ax, x, z, y, label, positive=False):
    vmax = max(float(np.nanpercentile(abs(y), 99.8)), 1e-15)
    im = ax.pcolormesh(
        x * 1e3,
        z * 1e3,
        y,
        shading="nearest",
        rasterized=True,
        cmap="viridis" if positive else "RdBu_r",
        vmin=0 if positive else -vmax,
        vmax=vmax,
    )
    ax.set(xlabel="Transverse distance (mm)", ylabel="Downstream position (mm)")
    ax.invert_yaxis()
    fig.colorbar(im, ax=ax, label=label, shrink=0.8)


def raw_figures(root, rows, fields):
    free = [r for r in rows if r["kind"] == "free" and r["role"] == "train"]
    if free:
        fig, ax = plt.subplots(1, 2, figsize=(8, 3), layout="constrained")
        for r in free:
            with np.load(root / "runs" / r["id"] / "raw.npz") as f:
                ax[0].plot(f["time_s"] * 1e6, f["charge_C"][:, 0] / E, alpha=0.7, lw=0.65)
                ax[0].axvline(f["time_s"][r["burn"]] * 1e6, color="grey", lw=0.5)
        ax[0].set(xlabel="Time (µs)", ylabel="Charge (e)", title="Isolated grain")
        ax[1].errorbar(
            np.arange(1, len(free) + 1),
            [r["Q_e_mean"] for r in free],
            yerr=[r["Q_e_se"] for r in free],
            fmt="o",
            color=BLUE,
            capsize=3,
        )
        q, s = pool(free, "Q_e")
        ax[1].axhspan(q - s, q + s, color=BLUE, alpha=0.13)
        ax[1].axhline(q, color=BLUE)
        ax[1].set(
            xlabel="Independent run", ylabel="Mean charge (e)", title="Mean ± one standard error"
        )
        emit(root, fig, "isolated")
    if fields:
        fig, ax = plt.subplots(figsize=(5, 3.4), layout="constrained")
        f, s = np.array([m["drag_fN"] for m in fields]).T
        ax.errorbar([m["q_e"] for m in fields], f, yerr=s, fmt="o-", capsize=3, color=BLUE)
        ax.set(
            xlabel="Fixed charge (e)",
            ylabel="Downstream ion drag (fN)",
            title="Mean ± one standard error",
        )
        emit(root, fig, "ion_drag")
    for m in fields:
        x, z, y, s = m["rho_m"], m["z_m"], m["phi_V"], m["se_V"]
        radius = np.hypot(x[None, :], z[:, None])
        valid = radius >= REF["dust_diameter_m"] / 2
        bare = K * m["q_e"] * E / np.where(valid, radius, np.nan)
        fig, axes = plt.subplots(1, 3, figsize=(10, 4), layout="constrained")
        for ax, a, label, pos in zip(
            axes,
            (y, y + bare, s),
            ("Ion response", "Total perturbation", "Standard error"),
            (0, 0, 1),
        ):
            panel(fig, ax, x, z, np.where(valid, a * 1e3, np.nan), "mV", pos)
            ax.set_title(label)
        fig.suptitle(f"Fixed charge {m['q_e']:.2f} e")
        emit(root, fig, f"potential_{m['q_e']:.6f}")
        fig, axes = plt.subplots(1, 2, figsize=(8, 3), layout="constrained")
        axes[0].plot(z * 1e3, np.where(valid[:, 0], y[:, 0], np.nan) * 1e3, color=BLUE)
        axes[0].fill_between(
            z * 1e3, (y[:, 0] - s[:, 0]) * 1e3, (y[:, 0] + s[:, 0]) * 1e3, alpha=0.17
        )
        axes[0].set(xlabel="Downstream position (mm)", ylabel="Ion response (mV)", title="On axis")
        for j in np.unique([np.argmin(abs(z - t)) for t in (0.00015, 0.00035, 0.0007)]):
            axes[1].errorbar(
                x * 1e3, y[j] * 1e3, yerr=s[j] * 1e3, fmt=".-", lw=1, label=f"{z[j]*1e3:.2f} mm"
            )
        axes[1].set(
            xlabel="Transverse distance (mm)",
            ylabel="Ion response (mV)",
            title="Downstream sections",
        )
        axes[1].legend(frameon=False)
        emit(root, fig, f"sections_{m['q_e']:.6f}")
    pairs = [r for r in rows if r["kind"] == "pair" and r["role"] == "train"]
    if pairs:
        fig, axes = plt.subplots(1, 2, figsize=(7, 4), layout="constrained")
        for ax, k, title in zip(axes, ("Q_e_mean", "Q_e_se"), ("Charge (e)", "Standard error (e)")):
            scatter = ax.scatter(
                [r["rho_m"] * 1e3 for r in pairs],
                [r["z_m"] * 1e3 for r in pairs],
                c=[r[k] for r in pairs],
                s=25,
                cmap="viridis",
            )
            fig.colorbar(scatter, ax=ax, shrink=0.8)
            ax.set(
                title=title, xlabel="Transverse distance (mm)", ylabel="Downstream position (mm)"
            )
            ax.invert_yaxis()
        emit(root, fig, "pair_measurements")
        if free:
            from target import config

            frozen = config(root)
            if frozen:
                q = frozen["q_e"]
            fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), layout="constrained")
            for ax, vert in zip(axes, (True, False)):
                axis = "z_m" if vert else "rho_m"
                axis0 = "rho_m" if vert else "z_m"
                selected = sorted(
                    [r for r in pairs if abs(r[axis0]) < 1e-12], key=lambda r: r[axis]
                )
                for sign in (-1, 1):
                    segment = [row for row in selected if row[axis] * sign > 0]
                    if segment:
                        ax.errorbar(
                            [r[axis] * 1e3 for r in segment],
                            [r["Q_e_mean"] for r in segment],
                            yerr=[r["Q_e_se"] for r in segment],
                            fmt="o-",
                            ms=3,
                            color=BLUE,
                        )
                ax.axhspan(q - 0.01 * abs(q), q + 0.01 * abs(q), color=ORANGE, alpha=0.15)
                ax.axhline(q, color=ORANGE, ls="--")
                ax.set(
                    xlabel="Downstream position (mm)" if vert else "Transverse distance (mm)",
                    ylabel="Charge (e)",
                    title="Mean ± SE and 1% reference band",
                )
            emit(root, fig, "pair_profiles")


def fit_figures(root, model, name, rows, fields, profiles):
    pair = name == "pair"
    d = model.tables[name]
    scale, unit = (1 / E, "e") if pair else (1.0e3, "mV")
    inner = MIN_R if pair else REF["dust_diameter_m"] / 2
    q = None if pair else fields[len(fields) // 2]["q_e"] * E
    if pair:
        p = [r for r in rows if r["kind"] == "pair" and r["role"] in ("train", "test")]
        rx, rz, obs, se = [
            np.asarray([r[k] for r in p]) for k in ("rho_m", "z_m", "Q_e_mean", "Q_e_se")
        ]
        x = np.linspace(0, d["kr"][-1], 120)
        z = np.linspace(d["kz"][0], d["kz"][-1], 250)
    else:
        m = fields[len(fields) // 2]
        x, z = m["rho_m"], m["z_m"]
        X, Z = np.meshgrid(x, z)
        mask = np.hypot(X, Z) >= inner
        rx, rz, obs, se = X[mask], Z[mask], m["phi_V"][mask] * 1e3, m["se_V"][mask] * 1e3
        with np.load(root / "analysis" / "wake_boot.npz") as boot:
            grid = np.linspace(d["kq"][0], d["kq"][-1], 200)
            ci = np.quantile(model._q(d, grid) @ boot["force"].T, [0.025, 0.975], axis=1)
        fig, ax = plt.subplots(figsize=(5, 3), layout="constrained")
        ax.fill_between(grid / E, *ci * 1e15, color=BLUE, alpha=0.16)
        ax.plot(grid / E, model.drag(grid, allow_unverified=True) * 1e15, color=BLUE)
        f, s = np.array([a["drag_fN"] for a in fields]).T
        ax.errorbar([a["q_e"] for a in fields], f, yerr=s, fmt="o", color=ORANGE, capsize=2)
        ax.set(xlabel="Charge (e)", ylabel="Ion drag (fN)", title="Measurements and spline")
        emit(root, fig, "drag_fit")
    X, Z = np.meshgrid(x, z)
    mask = np.hypot(X, Z) >= inner
    values = np.full_like(X, np.nan)
    values[mask] = model.evaluate(X[mask], Z[mask], q, allow_unverified=True) * scale
    pred = model.evaluate(rx, rz, q, allow_unverified=True) * scale
    fig, axes = plt.subplots(1, 3, figsize=(10, 4), layout="constrained")
    offset = d["q0"] / E if pair else 0.0
    panel(fig, axes[1], x, z, values - offset, unit)
    provisional = pair and not bool(d.get("boundary_confirmed", True))
    axes[1].set_title("Interior preview" if provisional else "Spline")
    for ax, y, label in [
        (axes[0], obs - offset, "Measured change"),
        (axes[2], obs - pred, "Measurement − fit"),
    ]:
        lim = max(np.nanpercentile(abs(y), 99), 1.0e-12)
        pl = ax.scatter(
            rx * 1e3,
            rz * 1e3,
            c=y,
            s=13 if pair else 3,
            cmap="RdBu_r",
            vmax=lim,
            vmin=-lim,
            rasterized=True,
        )
        ax.set(title=label, xlabel="Transverse distance (mm)", ylabel="Downstream position (mm)")
        ax.invert_yaxis()
        fig.colorbar(pl, ax=ax, label=unit, shrink=0.8)
    if pair:
        theta = np.linspace(0, np.pi, 301)
        from scipy.interpolate import CubicSpline

        r_edge = (
            np.interp(theta, d["angles"], d["limits"])
            if provisional
            else CubicSpline(d["angles"], d["limits"], bc_type="clamped")(theta)
        )
        if provisional:
            fig.suptitle("Dashed line: sampling envelope only. The 1% criterion is unresolved.")
        for ax in axes:
            ax.plot(1e3 * r_edge * np.sin(theta), 1e3 * r_edge * np.cos(theta), "k--", lw=0.9)
    emit(root, fig, name + "_comparison")
    for direction in ("vertical", "horizontal"):
        vertical = direction == "vertical"
        u = (
            np.linspace(d["kz"][0], d["kz"][-1], 501)
            if vertical
            else np.linspace(inner, d["kr"][-1], 251)
        )
        keep = abs(u) >= inner
        points = (np.zeros(keep.sum()), u[keep]) if vertical else (u[keep], np.zeros(keep.sum()))
        mean, lo, hi = profiles(root, model, name, points, q)
        np.savez_compressed(
            root / "analysis" / f"{name}_{direction}.npz",
            coordinate_m=u[keep],
            mean=mean,
            low=lo,
            high=hi,
        )
        fig, axes = plt.subplots(3, 1, figsize=(6, 6), sharex=True, layout="constrained")
        for order, (ax, i) in enumerate(zip(axes, [0, 2, 5] if vertical else [0, 1, 3])):
            factor = scale * 1.0e-3 ** order
            curves = np.full((3, len(u)), np.nan)
            curves[:, keep] = np.stack((mean[i], lo[i], hi[i])) * factor
            ax.fill_between(u * 1e3, *curves[1:], color=BLUE, alpha=0.17)
            ax.plot(u * 1e3, curves[0], color=BLUE)
            ax.set_ylabel([unit, unit + "/mm", unit + "/mm²"][order])
        cut = abs(rx if vertical else rz) < 1.0e-11
        axes[0].errorbar(
            (rz if vertical else rx)[cut] * 1e3,
            obs[cut],
            yerr=se[cut],
            fmt=".",
            color=ORANGE,
            capsize=2,
        )
        axes[0].set_title(
            ("Interior preview · " if provisional else "")
            + "Value and derivatives · conditional 95% bands"
        )
        axes[-1].set_xlabel(
            ("Downstream position" if vertical else "Transverse distance") + " (mm)"
        )
        emit(root, fig, name + "_" + direction)
