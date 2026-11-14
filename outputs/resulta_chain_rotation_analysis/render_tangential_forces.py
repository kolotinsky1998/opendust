from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


REPO = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent
RESULTS = Path("/Users/daniilkolotinsky/Downloads/resulta_chain_rotation")
EXPERIMENT = (
    REPO
    / "examples"
    / "ChainRotationExperiment"
    / "experiment2_marker13_mean_rotation_frame.csv"
)
CASE_RE = re.compile(r"Te_(\d+)eV_n_(1e\d+)")
COLORS = {1.0e14: "#1f77b4", 1.0e15: "#ff7f0e"}


def font(size: int, bold: bool = False):
    name = "Arial Bold.ttf" if bold else "Arial.ttf"
    path = Path("/System/Library/Fonts/Supplemental") / name
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default()


TITLE, SUBTITLE, LABEL, TICK, LEGEND = (
    font(30, True),
    font(23, True),
    font(20),
    font(16),
    font(16),
)


def correlated_estimate(series, dt_s):
    series = np.asarray(series, dtype=float)
    mean = float(np.mean(series))
    standard_deviation = float(np.std(series, ddof=1))
    centered = series - mean
    if standard_deviation == 0.0:
        tau_steps = 0.5
    else:
        fft_size = 1 << (2 * series.size - 1).bit_length()
        transformed = np.fft.rfft(centered, n=fft_size)
        covariance = np.fft.irfft(transformed * np.conjugate(transformed), n=fft_size)[
            : series.size
        ]
        covariance /= np.arange(series.size, 0, -1, dtype=float)
        rho = covariance / covariance[0]
        paired = rho[1:-1:2] + rho[2::2]
        stopped = np.flatnonzero(paired <= 0.0)
        pair_count = int(stopped[0]) if stopped.size else int(paired.size)
        cutoff = 2 * pair_count
        tau_steps = max(0.5, 0.5 + float(np.sum(rho[1 : cutoff + 1])))
    inefficiency = max(1.0, 2.0 * tau_steps)
    effective_samples = min(float(series.size), series.size / inefficiency)
    sem = standard_deviation * math.sqrt(inefficiency / series.size)
    return {
        "mean": mean,
        "std": standard_deviation,
        "sem": sem,
        "ci95": 1.96 * sem,
        "tau_int_s": tau_steps * dt_s,
        "effective_sample_size": effective_samples,
    }


def load_experiment():
    values = {}
    with EXPERIMENT.open(newline="") as stream:
        for row in csv.DictReader(stream):
            particle_id = int(row["particle_id"])
            x_m, y_m = float(row["x_m"]), float(row["y_m"])
            radius_m = math.hypot(x_m, y_m)
            tangent_x, tangent_y = -y_m / radius_m, x_m / radius_m
            tangential_force_N = (
                float(row["F_tangential_x_N"]) * tangent_x
                + float(row["F_tangential_y_N"]) * tangent_y
            )
            values[particle_id] = {
                "x_m": x_m,
                "y_m": y_m,
                "radius_m": radius_m,
                "tangent_x": tangent_x,
                "tangent_y": tangent_y,
                "force_N": tangential_force_N,
            }
    return values


def load_models(experiment):
    records = []
    for case_dir in sorted(RESULTS.glob("Te_*eV_n_1e*")):
        match = CASE_RE.fullmatch(case_dir.name)
        artifact = case_dir / "iteration_05_quadratic.npz"
        metadata_path = case_dir / "iteration_05_quadratic.json"
        if match is None or not artifact.exists() or not metadata_path.exists():
            continue
        temperature, density = float(match.group(1)), float(match.group(2))
        if density >= 1.0e16:
            continue
        metadata = json.loads(metadata_path.read_text())
        with np.load(artifact, allow_pickle=False) as arrays:
            particle_ids = np.asarray(arrays["particle_ids"], dtype=int)
            tangent = np.asarray(
                [
                    (experiment[int(pid)]["tangent_x"], experiment[int(pid)]["tangent_y"])
                    for pid in particle_ids
                ]
            )
            history = np.asarray(arrays["total_force_history_N"], dtype=float)[
                int(metadata["burn_in_step"]) :, :, :2
            ]
        projected = np.einsum("tpc,pc->tp", history, tangent)
        for index, particle_id in enumerate(particle_ids):
            estimate = correlated_estimate(projected[:, index], float(metadata["dt_s"]))
            item = experiment[int(particle_id)]
            records.append(
                {
                    "case": case_dir.name,
                    "temperature_eV": temperature,
                    "density_m3": density,
                    "particle_id": int(particle_id),
                    "x_m": item["x_m"],
                    "y_m": item["y_m"],
                    "radius_m": item["radius_m"],
                    "tangent_x": item["tangent_x"],
                    "tangent_y": item["tangent_y"],
                    "model_mean_tangential_force_N": estimate["mean"],
                    "model_sem_tangential_force_N": estimate["sem"],
                    "model_ci95_half_width_N": estimate["ci95"],
                    "model_tau_int_s": estimate["tau_int_s"],
                    "model_effective_sample_size": estimate["effective_sample_size"],
                    "experimental_tangential_force_N": item["force_N"],
                    "model_minus_experiment_N": estimate["mean"] - item["force_N"],
                }
            )
    return records


def text_center(draw, x, y, value, used_font, fill="#111111"):
    box = draw.textbbox((0, 0), value, font=used_font)
    draw.text((x - (box[2] - box[0]) / 2, y), value, font=used_font, fill=fill)


def draw_dashed(draw, points, fill="#111111", width=3):
    for first, second in zip(points[:-1], points[1:]):
        for segment in range(0, 9, 2):
            a, b = segment / 9, min((segment + 1) / 9, 1.0)
            draw.line(
                (
                    first[0] + a * (second[0] - first[0]),
                    first[1] + a * (second[1] - first[1]),
                    first[0] + b * (second[0] - first[0]),
                    first[1] + b * (second[1] - first[1]),
                ),
                fill=fill,
                width=width,
            )


def render(records, experiment, residual=False):
    width, height = 1800, 650
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title = (
        "Tangential-force residual: model - experiment"
        if residual
        else "Signed tangential force around laboratory origin"
    )
    text_center(draw, width / 2, 17, title, TITLE)
    temperatures = sorted({row["temperature_eV"] for row in records})
    left, right, top, bottom, gap = 105, 40, 78, 78, 55
    panel_w = (width - left - right - gap * (len(temperatures) - 1)) / len(temperatures)
    panel_h = height - top - bottom
    plotted_values = []
    for row in records:
        center = (
            row["model_minus_experiment_N"]
            if residual
            else row["model_mean_tangential_force_N"]
        ) * 1e12
        half = row["model_ci95_half_width_N"] * 1e12
        plotted_values.extend((center - half, center + half))
    if not residual:
        plotted_values.extend(item["force_N"] * 1e12 for item in experiment.values())
    y_min = min(0.0, min(plotted_values))
    y_max = max(0.0, max(plotted_values))
    padding = max((y_max - y_min) * 0.12, 0.05)
    y_min, y_max = y_min - padding, y_max + padding

    for column, temperature in enumerate(temperatures):
        x0 = left + column * (panel_w + gap)
        y0 = top
        plot_left, plot_right = x0 + 65, x0 + panel_w - 18
        plot_top, plot_bottom = y0 + 42, y0 + panel_h - 45
        text_center(draw, x0 + panel_w / 2, y0, f"Te = {temperature:g} eV", SUBTITLE)
        draw.rectangle((plot_left, plot_top, plot_right, plot_bottom), outline="#333333", width=2)

        def xp(particle):
            return plot_left + (particle - 1) / 7 * (plot_right - plot_left)

        def yp(value):
            return plot_bottom - (value - y_min) / (y_max - y_min) * (plot_bottom - plot_top)

        for tick_index in range(6):
            value = y_min + tick_index * (y_max - y_min) / 5
            y = yp(value)
            draw.line((plot_left, y, plot_right, y), fill="#dddddd", width=1)
            if column == 0:
                label = f"{value:.2f}"
                box = draw.textbbox((0, 0), label, font=TICK)
                draw.text((plot_left - box[2] - 8, y - 9), label, font=TICK, fill="#333333")
        draw.line((plot_left, yp(0.0), plot_right, yp(0.0)), fill="#555555", width=2)
        for particle in range(1, 9):
            x = xp(particle)
            draw.line((x, plot_bottom, x, plot_bottom + 5), fill="#333333")
            text_center(draw, x, plot_bottom + 8, str(particle), TICK)

        panel_rows = [row for row in records if row["temperature_eV"] == temperature]
        densities = sorted({row["density_m3"] for row in panel_rows})
        for density in densities:
            series = sorted(
                (row for row in panel_rows if row["density_m3"] == density),
                key=lambda row: row["particle_id"],
            )
            values = [
                (
                    row["model_minus_experiment_N"]
                    if residual
                    else row["model_mean_tangential_force_N"]
                )
                * 1e12
                for row in series
            ]
            points = [(xp(row["particle_id"]), yp(value)) for row, value in zip(series, values)]
            draw.line(points, fill=COLORS[density], width=4)
            for row, value, (x, y) in zip(series, values, points):
                half = row["model_ci95_half_width_N"] * 1e12
                low, high = yp(value - half), yp(value + half)
                draw.line((x, low, x, high), fill=COLORS[density], width=2)
                draw.line((x - 5, low, x + 5, low), fill=COLORS[density], width=2)
                draw.line((x - 5, high, x + 5, high), fill=COLORS[density], width=2)
                draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=COLORS[density], outline="white")

        if not residual:
            experiment_points = [
                (xp(particle_id), yp(experiment[particle_id]["force_N"] * 1e12))
                for particle_id in sorted(experiment)
            ]
            draw_dashed(draw, experiment_points)
            for x, y in experiment_points:
                draw.polygon(((x, y - 6), (x + 6, y), (x, y + 6), (x - 6, y)), fill="#111111")

        legend_x, legend_y = plot_left + 12, plot_top + 10
        for index, density in enumerate(densities):
            y = legend_y + 24 * index
            draw.line((legend_x, y + 7, legend_x + 30, y + 7), fill=COLORS[density], width=4)
            draw.text((legend_x + 38, y), f"n0={density:.0e} m^-3", font=LEGEND, fill="#222222")
        if not residual:
            y = legend_y + 24 * len(densities)
            draw.line((legend_x, y + 7, legend_x + 30, y + 7), fill="#111111", width=3)
            draw.text((legend_x + 38, y), "experiment", font=LEGEND, fill="#111111")
        text_center(draw, x0 + panel_w / 2, y0 + panel_h + 14, "particle number", LABEL)

    ylabel = "F_phi(model) - F_phi(experiment) [pN]" if residual else "signed F_phi [pN]"
    layer = Image.new("RGBA", (480, 42), (255, 255, 255, 0))
    ImageDraw.Draw(layer).text((0, 5), ylabel, font=LABEL, fill="#111111")
    rotated = layer.rotate(90, expand=True)
    image.paste(rotated, (5, int(top + panel_h / 2 - rotated.height / 2)), rotated)
    return image


def main():
    experiment = load_experiment()
    records = load_models(experiment)
    if not records:
        raise RuntimeError("No completed n0 < 1e16 cases were found")
    with (OUTPUT / "tangential_force_comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    summaries = []
    for case in sorted({row["case"] for row in records}):
        case_rows = [row for row in records if row["case"] == case]
        residuals = np.asarray([row["model_minus_experiment_N"] for row in case_rows]) * 1e12
        model = np.asarray([row["model_mean_tangential_force_N"] for row in case_rows])
        measured = np.asarray([row["experimental_tangential_force_N"] for row in case_rows])
        summaries.append(
            {
                "case": case,
                "temperature_eV": case_rows[0]["temperature_eV"],
                "density_m3": case_rows[0]["density_m3"],
                "bias_pN": float(np.mean(residuals)),
                "rmse_pN": float(np.sqrt(np.mean(residuals**2))),
                "correlation": float(np.corrcoef(model, measured)[0, 1]),
            }
        )
    with (OUTPUT / "tangential_force_fit_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    comparison = render(records, experiment, residual=False)
    comparison.save(OUTPUT / "tangential_force_comparison.png", dpi=(150, 150))
    comparison.save(OUTPUT / "tangential_force_comparison.pdf", "PDF", resolution=150.0)
    residuals = render(records, experiment, residual=True)
    residuals.save(OUTPUT / "tangential_force_residuals.png", dpi=(150, 150))
    residuals.save(OUTPUT / "tangential_force_residuals.pdf", "PDF", resolution=150.0)


if __name__ == "__main__":
    main()
