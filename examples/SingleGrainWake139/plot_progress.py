"""Rebuild a progress report from the target controller's saved statistics. No Slurm calls."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import TwoSlopeNorm, SymLogNorm
from matplotlib.ticker import ScalarFormatter, NullLocator
import numpy as np
from analyse import pool, write_table
from common import E, K, REF
from refine import group_by

INK, BLUE, RED, GOLD, GREEN = "#192e45", "#136397", "#bb4529", "#a06200", "#008578"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#b4c2cd",
        "font.size": 11,
        "axes.titlesize": 13,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "pdf.fonttype": 42,
        "legend.frameon": False,
        "axes.titlelocation": "left",
        "axes.titlepad": 11,
        "axes.axisbelow": True,
        "lines.linewidth": 1.8,
        "axes.labelpad": 6,
    }
)


def page(title, foot, cols=2):
    f, axs = plt.subplots(1, cols, figsize=(12, 6.45), squeeze=False)
    f.subplots_adjust(left=0.095, right=0.974, bottom=0.205, top=0.80, wspace=0.28)
    f.text(0.05, 0.91, title, fontsize=19, weight="bold")
    f.text(0.05, 0.04, foot, color="#415a70", fontsize=10, linespacing=1.45)
    for ax in axs[0]:
        ax.grid(axis="y", color="#dfe6ed", lw=0.8)
        ax.tick_params(length=3)
    return f, axs[0]


def data_table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def pair_plots(emit, out, rows, q):
    groups = group_by(
        [r for r in rows if r["kind"] == "pair" and r["role"] != "test"], ["rho_m", "z_m"]
    )
    pts = []
    for (r, z), samples in sorted(groups.items()):
        mu, se = pool(samples, "Q_e")
        pts.append(
            dict(
                rho_mm=r * 1e3,
                z_mm=z * 1e3,
                d_mm=np.hypot(r, z) * 1e3,
                theta_deg=np.degrees(np.arctan2(r, z)),
                Q_e=mu,
                SE_e=se,
                n=len(samples),
                flagged=sum(bool(s["warnings"]) for s in samples),
            )
        )
    write_table(out / "charge.csv", pts)
    f, axes = page(
        "Заряд второй пылинки в трёх направлениях",
        "Точки — средние по доступным реализациям в каждой позиции. Отрезки показывают ±1 стандартную ошибку.\n"
        "Кольцом отмечены позиции с предупреждениями о дрейфе или малом числе независимых наблюдений.",
    )
    for i, ax in enumerate(axes):
        ax.axhspan(q - 0.01 * abs(q), q + 0.01 * abs(q), color="#e5f1ed")
        ax.axhline(q, ls="--", lw=1.2, color=INK)
        for angle, color, marker, name in [
            (0, BLUE, "o", "По потоку"),
            (90, GREEN, "s", "Поперёк"),
            (180, RED, "^", "Против потока"),
        ]:
            sel = sorted(
                (
                    p
                    for p in pts
                    if abs(p["theta_deg"] - angle) < 1e-5 and (not i or p["d_mm"] >= 0.34999)
                ),
                key=lambda p: p["d_mm"],
            )
            ax.errorbar(
                [p["d_mm"] for p in sel],
                [p["Q_e"] for p in sel],
                yerr=[p["SE_e"] for p in sel],
                fmt=marker + "-",
                color=color,
                ms=5,
                capsize=2.8,
                elinewidth=1.15,
                label=name,
            )
            for p in sel:
                if p["flagged"]:
                    ax.scatter(
                        p["d_mm"], p["Q_e"], s=105, facecolor="none", edgecolor=INK, lw=1, zorder=5
                    )
        ax.set_xscale("log")
        ax.set_xticks(
            [0.35, 0.5, 0.7, 1, 1.5, 2, 3] if i else [0.05, 0.1, 0.2, 0.35, 0.65, 1, 1.5, 3]
        )
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set(
            xlabel="Расстояние между центрами, мм",
            ylabel=r"Заряд $Q_2/e$",
            title=["a   Весь диапазон", "b   Дальняя часть профиля"][i],
        )
    axes[0].legend(loc="upper right", fontsize=10)
    axes[1].text(
        0.98,
        0.95,
        r"$Q_0/e$ = " + f"−{abs(q):.1f}    •    полоса ±1%",
        ha="right",
        va="top",
        transform=axes[1].transAxes,
        fontsize=10,
    )
    axes[1].set_ylim(top=max(axes[1].get_ylim()[1], q + 470))
    emit(f, "charge")
    f, axes = page(
        "Где измерен заряд второй пылинки",
        f"{len(pts)} положений, {sum(p['n'] for p in pts)} расчётов. Угол отсчитан от направления потока. Шкала расстояния логарифмическая.\n"
        "Каждый кружок соответствует измерению. Пустые участки пока не интерполированы.",
    )
    f.subplots_adjust(left=0.085, wspace=0.30)
    for i, ax in enumerate(axes):
        vals = np.array([p["SE_e"] if i else p["Q_e"] - q for p in pts])
        ax.set_yscale("log")
        ax.set_yticks([0.05, 0.075, 0.11, 0.15, 0.2, 0.35, 0.65, 1, 1.5, 3])
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xticks([0, 45, 90, 135, 180])
        ax.set(
            xlim=(-12, 192),
            ylim=(0.041, 3.9),
            xlabel="Угол к потоку, градусы",
            ylabel="Расстояние, мм",
            title=["a   Изменение заряда", "b   Стандартная ошибка"][i],
        )
        opts = {"vmin": 0, "cmap": "viridis"} if i else {"cmap": "RdBu_r", "norm": TwoSlopeNorm(0)}
        sc = ax.scatter(
            [p["theta_deg"] for p in pts],
            [p["d_mm"] for p in pts],
            s=85,
            c=vals,
            edgecolor="#466078",
            lw=0.65,
            **opts,
        )
        f.colorbar(sc, ax=ax, pad=0.03, label=[r"$(Q_2-Q_0)/e$", r"$\mathrm{SE}(Q_2)/e$"][i])
    emit(f, "positions")


def boundary(emit, folder):
    checks = data_table(folder / "boundary_checks.csv")
    lo, hi = np.array([[float(row[k]) * 100 for row in checks] for k in ("low", "high")])
    labels = []
    for row in checks:
        r, z = float(row["rho_m"]), float(row["z_m"])
        labels.append(f"{np.degrees(np.arctan2(r,z)):.0f}°   ·   {np.hypot(r,z)*1e3:.2f} мм")
    n = sum(row["status"] == "inside" for row in checks)
    f, (ax,) = page(
        f"Дальний предел   ·   допуск подтверждён в {n} из {len(checks)} точек",
        "Зелёная полоса — допуск ±1%. Отрезки — совместные интервалы с учётом неопределённости опорного заряда\n"
        "и последовательных проверок. Для подтверждения весь интервал каждой точки должен лежать внутри полосы.",
        1,
    )
    f.subplots_adjust(left=0.19, right=0.95)
    ax.axvspan(-1, 1, color="#dff2ea")
    ax.axvline(0, color=INK, lw=1, ls="--")
    for x in (-1, 1):
        ax.axvline(x, color=GREEN, lw=1.1)
    for i, (a, b, row) in enumerate(zip(lo, hi, checks)):
        color = {"inside": GREEN, "uncertain": BLUE, "outside": RED}[row["status"]]
        ax.errorbar((a + b) / 2, i, xerr=(b - a) / 2, color=color, fmt="o", capsize=4)
    lim = max(2.5, 1.05 * max(abs(lo).max(), abs(hi).max()))
    ax.set_yticks(range(len(labels)), labels)
    ax.set(
        xlim=(-lim, lim),
        ylim=(len(labels) - 0.4, -0.6),
        xlabel=r"Относительное изменение заряда  $(Q_2-Q_0)/|Q_0|$, %",
    )
    emit(f, "boundary")


def charge_label(q):
    return f"{q:g}".replace("-", "−")


def wake_plots(emit, folder, rows, out):
    drag = data_table(folder / "drag.csv")
    levels = np.array([float(d["q_e"]) for d in drag])
    data = []
    for q in levels:
        with np.load(folder / f"map_{q:.8f}.npz") as m:
            data.append(dict(m))
    m = data[len(data) // 2]
    z = m["z_m"] * 1e3
    rho = m["rho_m"] * 1e3

    def field_map(m):
        R, Z = np.meshgrid(rho, z)
        dist = np.hypot(R, Z) * 1e-3
        ion = m["phi_V"] * 1e3
        total = ion + K * E * m["q_e"] * 1e3 / np.where(
            dist >= REF["dust_diameter_m"] / 2, dist, np.nan
        )
        f, axes = page(
            "Кильватерный потенциал при " + r"$Q/e$ = " + charge_label(m["q_e"]),
            "Поток направлен вниз. Показано осесимметричное сечение после вычитания плазмы без пылинки.\n"
            "Панель b включает поле пылинки без внешнего поля. Шкала нелинейная, значения ниже −10 мВ показаны одним цветом.",
            3,
        )
        f.subplots_adjust(left=0.068, right=0.97, wspace=0.36, top=0.81, bottom=0.23)
        for i, (ax, v, opt) in enumerate(
            zip(
                axes,
                (ion, total, m["se_V"] * 1e3),
                [
                    dict(cmap="magma", vmin=-1, vmax=14),
                    dict(cmap="RdBu_r", norm=SymLogNorm(linthresh=1, vmin=-10, vmax=10)),
                    dict(cmap="viridis", vmin=0, vmax=0.4),
                ],
            )
        ):
            ax.grid(False)
            x = np.r_[-rho[:0:-1], rho]
            im = ax.pcolormesh(
                x, z, np.c_[v[:, :0:-1], v], shading="nearest", rasterized=True, **opt
            )
            ax.set(
                xlim=(-1.2, 1.2),
                ylim=(2.1, -1.1),
                aspect="equal",
                xlabel="x, мм",
                title=["a   Ионный вклад", "b   Сумма вкладов", "c   Стандартная ошибка"][i],
            )
            if i == 0:
                ax.set_ylabel("z, мм")
            ax.plot(0, 0, "o", ms=5, color=INK, mec="white", mew=0.9)
            bar = f.colorbar(
                im,
                ax=ax,
                location="bottom",
                pad=0.2,
                aspect=23,
                extend="min" if i == 1 else "neither",
            )
            bar.set_label("мВ", labelpad=1)
            if i == 1:
                bar.set_ticks([-10, -1, 0, 1, 10], labels=["−10", "−1", "0", "1", "10"])
        return f

    with PdfPages(out / "maps.pdf") as atlas:
        for level in data:
            fig = field_map(level)
            atlas.savefig(fig, dpi=240)
            plt.close(fig)
    emit(field_map(m), "potential")
    idx = np.argmin(abs(z - 0.35))
    f, axes = page(
        "Ионный вклад в потенциал вдоль и поперёк потока",
        "Линии соединяют узлы расчётной сетки. Полосы показывают ±1 стандартную ошибку с учётом контрольной плазмы.\n"
        "Общий контроль создаёт корреляцию между профилями при разных зарядах.",
    )
    for ax in axes:
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_ylabel("Потенциал, мВ")
    for m, c in zip([data[0], data[len(data) // 2], data[-1]], [BLUE, GREEN, RED]):
        for ax, x, cut in [(axes[0], z, (slice(None), 0)), (axes[1], rho, (idx, slice(None)))]:
            y = m["phi_V"][cut] * 1e3
            err = m["se_V"][cut] * 1e3
            ax.fill_between(x, y - err, y + err, color=c, alpha=0.16, lw=0)
            ax.plot(
                x, y, ".-", color=c, lw=1.35, ms=3.4, label=r"$Q/e$ = " + charge_label(m["q_e"])
            )
    axes[0].set(xlim=(-1.2, 2.2), title="a   На оси потока", xlabel="Продольная координата z, мм")
    axes[1].set(
        xlim=(0, 1.2), title=f"b   При z = {z[idx]:.3f} мм", xlabel="Расстояние от оси ρ, мм"
    )
    axes[1].legend(loc="upper right", fontsize=10)
    emit(f, "profiles")
    f, axes = page(
        "Ионное увлечение и потенциал при разных зарядах",
        "Отрезки — ±1 стандартная ошибка при фиксированном фоне. На панели a полоса показывает отдельно прямой вклад\n"
        "неопределённости общего фона. На панели b ошибка включает вычитание контрольного расчёта без пылинки.",
    )
    force, err, bg = np.array(
        [
            [float(d[k]) for d in drag]
            for k in ("drag_fN", "conditional_SE_fN", "common_direct_bg_SE_fN")
        ]
    )
    axes[0].fill_between(levels, force - bg, force + bg, color=BLUE, alpha=0.14, lw=0)
    axes[0].errorbar(levels, force, yerr=err, fmt="o-", color=BLUE, capsize=4)
    axes[0].set(title="a   Вертикальная сила", ylabel=r"$F_{\mathrm{ion},z}$, фН")
    ctrl, cs = pool([r for r in rows if r["kind"] == "control"], "wake_mV")
    means, ses = np.array(
        [
            pool(
                [
                    r
                    for r in rows
                    if r["kind"] == "fixed" and r["role"] == "train" and r["q_e"] == q
                ],
                "wake_mV",
            )
            for q in levels
        ]
    ).T
    axes[1].errorbar(levels, means - ctrl, yerr=np.hypot(ses, cs), fmt="o-", color=RED, capsize=4)
    axes[1].set(title="b   Среднее по узлам в следе", ylabel="Ионный потенциал, мВ")
    axes[1].text(
        0.96,
        0.94,
        "ρ ≤ 0.25 мм\n0 < z ≤ 0.80 мм",
        ha="right",
        va="top",
        transform=axes[1].transAxes,
        fontsize=10,
    )
    for ax in axes:
        ax.set_xlabel(r"Заряд пылинки $Q/e$")
    emit(f, "drag")


def main(root, out):
    folder = root / "analysis"
    summary = json.loads((folder / "summary.json").read_text())
    rows = [json.loads(p.read_text()) for p in sorted((root / "runs").glob("*/stats.json"))]
    if (
        summary["smoke"]
        or len(rows) != summary["runs"]
        or {r["id"] for r in rows} != {r["id"] for r in data_table(folder / "runs.csv")}
    ):
        raise ValueError("Use matching production statistics and analysis tables")
    out.mkdir(exist_ok=True, parents=True)
    with PdfPages(out / "wake139.pdf") as pdf:

        def emit(fig, name):
            pdf.savefig(fig, dpi=240)
            fig.savefig(out / (name + ".png"), dpi=190)
            plt.close(fig)

        pair_plots(emit, out, rows, summary["fixed_reference_e"])
        wake_plots(emit, folder, rows, out)
        if (folder / "boundary_checks.csv").is_file():
            boundary(emit, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("target_results"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    main(args.root, args.out or args.root / "figures" / "progress")
