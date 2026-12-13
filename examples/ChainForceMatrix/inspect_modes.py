"""Read matrices.npz and fields.json without JAX or the raw simulation histories."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.constants import Boltzmann

from reconstruction import drift


def inspect(folder):
    fields = json.loads((folder / "fields.json").read_text())
    params = fields["parameters"]
    gamma = params["gamma_s"]
    mass = fields["dust_mass_kg"]
    with np.load(folder / "matrices.npz") as data:
        d = -data["signed_axes_N_m"] / mass
    if d.shape != (24, 24) or not np.isfinite(d).all():
        raise ValueError("Expected a finite 24 x 24 signed matrix")
    horizontal = d[:8, :8]
    growth = {}
    for axis, block in (("z", d[16:, 16:]), ("xy", horizontal)):
        poles, vectors = np.linalg.eig(drift(block, gamma))
        order = np.argsort(-poles.real)
        shapes = vectors[:8, order].T
        shapes /= shapes[np.arange(len(shapes)), abs(shapes).argmax(axis=1), None]
        poles = poles[order]
        growth[axis] = poles[0].real
        np.savetxt(folder / f"modes_{axis}.csv",
                   np.column_stack([poles.real, poles.imag/(2*np.pi), shapes.real, shapes.imag]),
                   delimiter=",", comments="", header="growth_s_inv,frequency_Hz," +
                   ",".join(f"{part}_{i}" for part in ("real", "imag") for i in range(1, 9)))
        print(f"{axis}: max Re = {poles[0].real:.7g}/s, "
              f"|Im|/(2π) = {abs(poles[0].imag)/(2*np.pi):.6g} Hz")
    if growth["xy"] >= 0:
        raise ValueError("Horizontal dynamics unstable, see modes_xy.csv")

    options = params["spectra"]
    freq = np.fft.rfftfreq(options["segment"], options["dt_s"])
    omega = 2*np.pi*freq
    shift = (-omega**2 + 1j*gamma*omega)[:, None, None]
    h = np.linalg.inv(horizontal + shift*np.eye(8))
    response = omega[:, None]**2 * (abs(h)**2).sum(axis=2)
    g = response * (2*gamma*Boltzmann*params["neutral_temperature_K"]/mass)
    normalized = response * gamma**2
    # Axial symmetry gives the same spectrum for each horizontal axis.
    np.savetxt(folder / "spectra_xy.csv", np.column_stack([freq, omega, g, normalized]),
               delimiter=",", comments="", header="frequency_Hz,omega_rad_s," +
               ",".join(f"{name}_xy{i}" for name in ("G", "Gstar") for i in range(1, 9)))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 2, figsize=(10, 10), sharex=True, layout="constrained")
    fig.suptitle("Спектры скорости по x и y совпадают")
    for i, ax in enumerate(axes.flat):
        ax.plot(freq, normalized[:, i])
        ax.set_title(f"Частица {i+1}", loc="left")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.2)
    fig.supxlabel("Частота, Гц")
    fig.supylabel(r"$G_V^*$")
    fig.savefig(folder / "spectra_xy.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path(__file__).resolve().parent / "results_2p19")
    inspect(parser.parse_args().folder)
