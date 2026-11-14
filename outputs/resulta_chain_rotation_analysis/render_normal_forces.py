from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from render_tangential_forces import (
    COLORS,
    LABEL,
    LEGEND,
    SUBTITLE,
    TICK,
    TITLE,
    correlated_estimate,
    draw_dashed,
    text_center,
)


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


def load_experiment():
    values = {}
    with EXPERIMENT.open(newline="") as stream:
        for row in csv.DictReader(stream):
            particle_id = int(row["particle_id"])
            x_m, y_m = float(row["x_m"]), float(row["y_m"])
            radius_m = math.hypot(x_m, y_m)
            normal_x, normal_y = x_m / radius_m, y_m / radius_m
            normal_force_N = (
                float(row["F_normal_x_N"]) * normal_x
                + float(row["F_normal_y_N"]) * normal_y
            )
            values[particle_id] = {
                "x_m": x_m,
                "y_m": y_m,
                "radius_m": radius_m,
                "normal_x": normal_x,
                "normal_y": normal_y,
                "force_N": normal_force_N,
            }
    return values


def load_models(experiment):
    records, summaries = [], []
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
            unit_normal = np.asarray(
                [
                    (experiment[int(pid)]["normal_x"], experiment[int(pid)]["normal_y"])
                    for pid in particle_ids
                ]
            )
            start = int(metadata["burn_in_step"])
            force_history = np.asarray(arrays["total_force_history_N"], dtype=float)[
                start:, :, :2
            ]
            charge_history = np.asarray(arrays["charge_history_C"], dtype=float)[start:]

        raw_normal_history = np.einsum("tpc,pc->tp", force_history, unit_normal)
        raw_mean = np.mean(raw_normal_history, axis=0)
        charge_mean = np.mean(charge_history, axis=0)
        radii = np.asarray([experiment[int(pid)]["radius_m"] for pid in particle_ids])
        measured = np.asarray([experiment[int(pid)]["force_N"] for pid in particle_ids])
        radial_basis = charge_mean * radii
        target = measured - raw_mean
        gradient_V_m2 = float(np.dot(radial_basis, target) / np.dot(radial_basis, radial_basis))

        corrected_history = raw_normal_history + charge_history * radii * gradient_V_m2
        estimates = [
            correlated_estimate(corrected_history[:, index], float(metadata["dt_s"]))
            for index in range(particle_ids.size)
        ]
        corrected_mean = np.asarray([estimate["mean"] for estimate in estimates])
        residual = corrected_mean - measured
        raw_residual = raw_mean - measured
        degrees_of_freedom = max(1, particle_ids.size - 1)
        residual_variance = float(np.sum(residual**2) / degrees_of_freedom)
        gradient_sem_V_m2 = math.sqrt(residual_variance / float(np.dot(radial_basis, radial_basis)))

        for index, (particle_id, estimate) in enumerate(zip(particle_ids, estimates)):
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
                    "normal_x": item["normal_x"],
                    "normal_y": item["normal_y"],
                    "mean_charge_C": charge_mean[index],
                    "fitted_dE_dr_V_m2": gradient_V_m2,
                    "raw_model_normal_force_N": raw_mean[index],
                    "radial_field_force_N": charge_mean[index]
                    * gradient_V_m2
                    * radii[index],
                    "corrected_model_normal_force_N": estimate["mean"],
                    "corrected_model_sem_N": estimate["sem"],
                    "corrected_model_ci95_half_width_N": estimate["ci95"],
                    "corrected_model_tau_int_s": estimate["tau_int_s"],
                    "corrected_model_effective_sample_size": estimate[
                        "effective_sample_size"
                    ],
                    "experimental_normal_force_N": measured[index],
                    "corrected_model_minus_experiment_N": residual[index],
                }
            )
        summaries.append(
            {
                "case": case_dir.name,
                "temperature_eV": temperature,
                "density_m3": density,
                "dE_dr_V_m2": gradient_V_m2,
                "dE_dr_descriptive_sem_V_m2": gradient_sem_V_m2,
                "maximum_abs_radial_field_V_m": abs(gradient_V_m2)
                * float(np.max(radii)),
                "raw_bias_pN": float(np.mean(raw_residual) * 1e12),
                "raw_rmse_pN": float(np.sqrt(np.mean(raw_residual**2)) * 1e12),
                "corrected_bias_pN": float(np.mean(residual) * 1e12),
                "corrected_rmse_pN": float(np.sqrt(np.mean(residual**2)) * 1e12),
                "corrected_correlation": float(np.corrcoef(corrected_mean, measured)[0, 1]),
            }
        )
    return records, summaries


def render(records, experiment, residual=False):
    width, height = 1800, 650
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title = (
        "Normal-force residual after fitted radial field"
        if residual
        else "Normal force with fitted radial electric-field contribution"
    )
    text_center(draw, width / 2, 17, title, TITLE)
    temperatures = sorted({row["temperature_eV"] for row in records})
    left, right, top, bottom, gap = 105, 40, 78, 78, 55
    panel_w = (width - left - right - gap * (len(temperatures) - 1)) / len(temperatures)
    panel_h = height - top - bottom
    plotted_values = []
    value_key = (
        "corrected_model_minus_experiment_N"
        if residual
        else "corrected_model_normal_force_N"
    )
    for row in records:
        center = row[value_key] * 1e12
        half = row["corrected_model_ci95_half_width_N"] * 1e12
        plotted_values.extend((center - half, center + half))
    if not residual:
        plotted_values.extend(item["force_N"] * 1e12 for item in experiment.values())
    y_min, y_max = min(0.0, min(plotted_values)), max(0.0, max(plotted_values))
    padding = max((y_max - y_min) * 0.12, 0.1)
    y_min, y_max = y_min - padding, y_max + padding

    for column, temperature in enumerate(temperatures):
        x0 = left + column * (panel_w + gap)
        plot_left, plot_right = x0 + 65, x0 + panel_w - 18
        plot_top, plot_bottom = top + 42, top + panel_h - 45
        text_center(draw, x0 + panel_w / 2, top, f"Te = {temperature:g} eV", SUBTITLE)
        draw.rectangle((plot_left, plot_top, plot_right, plot_bottom), outline="#333333", width=2)

        def xp(particle):
            return plot_left + (particle - 1) / 7 * (plot_right - plot_left)

        def yp(value):
            return plot_bottom - (value - y_min) / (y_max - y_min) * (plot_bottom - plot_top)

        for tick_index in range(6):
            value = y_min + tick_index * (y_max - y_min) / 5
            y = yp(value)
            draw.line((plot_left, y, plot_right, y), fill="#dddddd")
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
            values = [row[value_key] * 1e12 for row in series]
            points = [(xp(row["particle_id"]), yp(value)) for row, value in zip(series, values)]
            draw.line(points, fill=COLORS[density], width=4)
            for row, value, (x, y) in zip(series, values, points):
                half = row["corrected_model_ci95_half_width_N"] * 1e12
                low, high = yp(value - half), yp(value + half)
                draw.line((x, low, x, high), fill=COLORS[density], width=2)
                draw.line((x - 5, low, x + 5, low), fill=COLORS[density], width=2)
                draw.line((x - 5, high, x + 5, high), fill=COLORS[density], width=2)
                draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=COLORS[density], outline="white")

        if not residual:
            experimental_points = [
                (xp(pid), yp(experiment[pid]["force_N"] * 1e12)) for pid in sorted(experiment)
            ]
            draw_dashed(draw, experimental_points)
            for x, y in experimental_points:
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
        text_center(draw, x0 + panel_w / 2, top + panel_h + 14, "particle number", LABEL)

    ylabel = "F_r(model) - F_r(experiment) [pN]" if residual else "signed normal F_r [pN]"
    layer = Image.new("RGBA", (430, 42), (255, 255, 255, 0))
    ImageDraw.Draw(layer).text((0, 5), ylabel, font=LABEL, fill="#111111")
    rotated = layer.rotate(90, expand=True)
    image.paste(rotated, (5, int(top + panel_h / 2 - rotated.height / 2)), rotated)
    return image


def main():
    experiment = load_experiment()
    records, summaries = load_models(experiment)
    if not records:
        raise RuntimeError("No completed n0 < 1e16 cases were found")
    with (OUTPUT / "normal_force_comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    with (OUTPUT / "normal_force_fit_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    comparison = render(records, experiment, residual=False)
    comparison.save(OUTPUT / "normal_force_comparison.png", dpi=(150, 150))
    comparison.save(OUTPUT / "normal_force_comparison.pdf", "PDF", resolution=150.0)
    residuals = render(records, experiment, residual=True)
    residuals.save(OUTPUT / "normal_force_residuals.png", dpi=(150, 150))
    residuals.save(OUTPUT / "normal_force_residuals.pdf", "PDF", resolution=150.0)


if __name__ == "__main__":
    main()
