from __future__ import annotations

import csv
import math
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
CASE_RE = re.compile(r"Te_(\d+)eV_n_(1e\d+)")
WIDTH, HEIGHT = 1800, 1080
COLORS = {1.0e14: "#1f77b4", 1.0e15: "#ff7f0e", 1.0e16: "#2ca02c"}


def font(size: int, bold: bool = False):
    name = "Arial Bold.ttf" if bold else "Arial.ttf"
    path = Path("/System/Library/Fonts/Supplemental") / name
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default()


TITLE = font(30, True)
SUBTITLE = font(23, True)
LABEL = font(20)
TICK = font(16)
LEGEND = font(16)
NOTE = font(15)


def load_data():
    records = []
    for case_dir in sorted(ROOT.glob("Te_*eV_n_1e*")):
        match = CASE_RE.fullmatch(case_dir.name)
        source = case_dir / "total_force_iterations.csv"
        if match is None or not source.exists():
            continue
        temperature = float(match.group(1))
        density = float(match.group(2))
        if density >= 1.0e16:
            continue
        with source.open(newline="") as stream:
            for row in csv.DictReader(stream):
                if int(row["iteration"]) != 5 or row["component"] not in {"x", "y"}:
                    continue
                records.append(
                    {
                        "case": case_dir.name,
                        "temperature_eV": temperature,
                        "density_m3": density,
                        "particle_id": int(row["particle_id"]),
                        "component": row["component"],
                        "mean_force_N": float(row["mean_force_N"]),
                        "sem_force_N": float(row["sem_force_N"]),
                    }
                )
    return records


def load_experiment():
    source = (
        ROOT.parents[1]
        / "examples"
        / "ChainRotationExperiment"
        / "experiment2_marker13_mean_rotation_frame.csv"
    )
    records = []
    with source.open(newline="") as stream:
        for row in csv.DictReader(stream):
            records.append(
                {
                    "case": "experiment",
                    "temperature_eV": "",
                    "density_m3": "",
                    "particle_id": int(row["particle_id"]),
                    "component": "x",
                    "mean_force_N": float(row["F_x_N"]),
                    "sem_force_N": "",
                }
            )
            records.append(
                {
                    "case": "experiment",
                    "temperature_eV": "",
                    "density_m3": "",
                    "particle_id": int(row["particle_id"]),
                    "component": "y",
                    "mean_force_N": float(row["F_y_N"]),
                    "sem_force_N": "",
                }
            )
    return records


def text_center(draw, xy, value, used_font, fill="#111111"):
    box = draw.textbbox((0, 0), value, font=used_font)
    draw.text((xy[0] - (box[2] - box[0]) / 2, xy[1]), value, font=used_font, fill=fill)


def render(records, experimental):
    image = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(image)
    text_center(draw, (WIDTH / 2, 18), "Final transverse forces: iteration 5", TITLE)

    left, right, top, bottom = 95, 35, 78, 75
    hgap, vgap = 45, 58
    temperatures = sorted({row["temperature_eV"] for row in records})
    panel_w = (WIDTH - left - right - (len(temperatures) - 1) * hgap) / len(temperatures)
    panel_h = (HEIGHT - top - bottom - vgap) / 2

    limits = {}
    for component in "xy":
        values = []
        for row in records:
            if row["component"] == component:
                mean = row["mean_force_N"] * 1e12
                ci = 1.96 * row["sem_force_N"] * 1e12
                values.extend((mean - ci, mean + ci))
        values.extend(
            row["mean_force_N"] * 1e12
            for row in experimental
            if row["component"] == component
        )
        bound = max(abs(min(values)), abs(max(values)), 0.1) * 1.12
        limits[component] = (-bound, bound)

    for r_index, component in enumerate("xy"):
        y_min, y_max = limits[component]
        for c_index, temperature in enumerate(temperatures):
            x0 = left + c_index * (panel_w + hgap)
            y0 = top + r_index * (panel_h + vgap)
            plot_left, plot_right = x0 + 63, x0 + panel_w - 15
            plot_top, plot_bottom = y0 + 42, y0 + panel_h - 42

            text_center(draw, (x0 + panel_w / 2, y0), f"Te = {temperature:g} eV", SUBTITLE)
            draw.rectangle((plot_left, plot_top, plot_right, plot_bottom), outline="#333333", width=2)

            def xp(particle):
                return plot_left + (particle - 1) / 7 * (plot_right - plot_left)

            def yp(value):
                return plot_bottom - (value - y_min) / (y_max - y_min) * (plot_bottom - plot_top)

            # Five symmetric ticks make panels directly comparable across temperature.
            for tick_index in range(5):
                value = y_min + tick_index * (y_max - y_min) / 4
                y = yp(value)
                draw.line((plot_left, y, plot_right, y), fill="#dddddd", width=1)
                if c_index == 0:
                    label = f"{value:.1f}"
                    box = draw.textbbox((0, 0), label, font=TICK)
                    draw.text((plot_left - box[2] - 8, y - 9), label, font=TICK, fill="#333333")
            draw.line((plot_left, yp(0.0), plot_right, yp(0.0)), fill="#555555", width=2)

            for particle in range(1, 9):
                x = xp(particle)
                draw.line((x, plot_bottom, x, plot_bottom + 5), fill="#333333", width=1)
                text_center(draw, (x, plot_bottom + 8), str(particle), TICK)

            panel_rows = [
                row
                for row in records
                if row["temperature_eV"] == temperature and row["component"] == component
            ]
            densities = sorted({row["density_m3"] for row in panel_rows})
            for density in densities:
                series = sorted(
                    (row for row in panel_rows if row["density_m3"] == density),
                    key=lambda row: row["particle_id"],
                )
                color = COLORS[density]
                points = [(xp(row["particle_id"]), yp(row["mean_force_N"] * 1e12)) for row in series]
                if len(points) > 1:
                    draw.line(points, fill=color, width=4)
                for row, (x, y) in zip(series, points):
                    ci = 1.96 * row["sem_force_N"] * 1e12
                    y_low, y_high = yp(row["mean_force_N"] * 1e12 - ci), yp(row["mean_force_N"] * 1e12 + ci)
                    draw.line((x, y_low, x, y_high), fill=color, width=2)
                    draw.line((x - 5, y_low, x + 5, y_low), fill=color, width=2)
                    draw.line((x - 5, y_high, x + 5, y_high), fill=color, width=2)
                    draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color, outline="white", width=1)

            experiment_series = sorted(
                (row for row in experimental if row["component"] == component),
                key=lambda row: row["particle_id"],
            )
            experiment_points = [
                (xp(row["particle_id"]), yp(row["mean_force_N"] * 1e12))
                for row in experiment_series
            ]
            for first, second in zip(experiment_points[:-1], experiment_points[1:]):
                # Dashed experimental line.
                segments = 7
                for segment in range(0, segments, 2):
                    a = segment / segments
                    b = min((segment + 1) / segments, 1.0)
                    draw.line(
                        (
                            first[0] + a * (second[0] - first[0]),
                            first[1] + a * (second[1] - first[1]),
                            first[0] + b * (second[0] - first[0]),
                            first[1] + b * (second[1] - first[1]),
                        ),
                        fill="#111111",
                        width=3,
                    )
            for x, y in experiment_points:
                draw.polygon(
                    ((x, y - 6), (x + 6, y), (x, y + 6), (x - 6, y)),
                    fill="#111111",
                )

            legend_x, legend_y = plot_left + 10, plot_top + 9
            for index, density in enumerate(densities):
                y = legend_y + 23 * index
                draw.line((legend_x, y + 7, legend_x + 27, y + 7), fill=COLORS[density], width=4)
                draw.text((legend_x + 35, y), f"n0={density:.0e} m^-3", font=LEGEND, fill="#222222")
            experiment_legend_y = legend_y + 23 * len(densities)
            draw.line(
                (legend_x, experiment_legend_y + 7, legend_x + 27, experiment_legend_y + 7),
                fill="#111111",
                width=3,
            )
            draw.text(
                (legend_x + 35, experiment_legend_y),
                "experiment: total force",
                font=LEGEND,
                fill="#111111",
            )
            if r_index == 1:
                text_center(draw, (x0 + panel_w / 2, y0 + panel_h + 13), "particle number", LABEL)
            if c_index == 0:
                label = f"F{component} [pN]"
                layer = Image.new("RGBA", (180, 40), (255, 255, 255, 0))
                layer_draw = ImageDraw.Draw(layer)
                layer_draw.text((0, 5), label, font=LABEL, fill="#111111")
                rotated = layer.rotate(90, expand=True)
                image.paste(rotated, (8, int(y0 + panel_h / 2 - rotated.height / 2)), rotated)

    return image


def main():
    records = load_data()
    experimental = load_experiment()
    if not records:
        raise RuntimeError("No final transverse-force records found")
    with (ROOT / "final_transverse_forces_grid.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records + experimental)
    image = render(records, experimental)
    image.save(ROOT / "final_transverse_forces_grid.png", dpi=(150, 150))
    image.save(ROOT / "final_transverse_forces_grid.pdf", "PDF", resolution=150.0)


if __name__ == "__main__":
    main()
