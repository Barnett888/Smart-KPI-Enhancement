"""Redraw the four comparison figures using archived forecast series and original split counts."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator

root = Path(__file__).resolve().parents[1]
out = root / "forecasts/archive_reproduction"
out.mkdir(parents=True, exist_ok=True)
fields = ["BU", "SEGMENT2", "GEO", "YEAR", "MONTH"]
pairs = [
    (
        "Chromebook · Asia Pacific",
        ("CHROMEBOOK", "COMMERCIAL", "AP"),
        (2021, 10),
        (2025, 2),
    ),
    ("Desktop · EMEA", ("GLOBAL DT", "COMMERCIAL", "EMEA"), (2021, 11), (2025, 3)),
    (
        "Consumer notebook · N. America",
        ("CONSUMER NB", "CONSUMER", "NA"),
        (2021, 10),
        (2025, 4),
    ),
    (
        "Business notebook · Brazil",
        ("COMMERCIAL NB", "COMMERCIAL", "BRAZIL"),
        (2021, 10),
        (2025, 5),
    ),
]
raw = pd.read_csv(root / "data/PCSD_BU_RAW_DATA.csv", keep_default_na=False).groupby(
    fields
)


def load(tag):
    return pd.read_csv(
        root / f"forecasts/results/{tag}_forecasts_ratio_0_8.csv",
        keep_default_na=False,
        na_values=[""],
    ).groupby(fields)


lgb = load("LGB")
plt.rcParams.update(
    {
        "font.size": 9.5,
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.labelcolor": "#263640",
        "xtick.color": "#394953",
        "ytick.color": "#394953",
        "text.color": "#172a35",
    }
)
blue = "#234e71"
green = "#007b70"
orange = "#b14819"
shade = "#e8ecef"


def setup(ax, xlim=(0, 120), xticks=(0, 60, 120)):
    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.grid(axis="y", color="#d7dfe3", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines["bottom"].set_color("#a4b1b7")
    ax.tick_params(length=0, pad=3, labelsize=8.8)
    ax.yaxis.set_major_locator(
        MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10], min_n_ticks=2)
    )
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, p: f"{x:g}"))


def legend(fig, handles, names, y):
    fig.legend(
        handles,
        names,
        loc="upper center",
        bbox_to_anchor=(0.52, y),
        frameon=False,
        ncol=len(names),
        handlelength=2.1,
        columnspacing=1.25,
        fontsize=9.2,
    )


def line(c, ls="-"):
    return Line2D([], [], color=c, ls=ls, lw=1.8)


def save(fig, name):
    fig.supxlabel("Monitoring age (days)", y=0.001, fontsize=10)
    fig.supylabel("Incidents per 100 devices", x=0.001, fontsize=10)
    fig.savefig(out / name, metadata={"CreationDate": None})
    plt.close(fig)


fig, axes = plt.subplots(2, 2, figsize=(6, 3.18), sharex=True)
fig.subplots_adjust(
    left=0.11, right=0.963, top=0.79, bottom=0.14, hspace=0.66, wspace=0.32
)
legend(
    fig,
    [line(blue), line(green, "--")],
    ["2021 cohort (complete)", "2025 cohort (incomplete)"],
    1.01,
)

for i, (ax, (title, key, older, newer)) in enumerate(zip(axes.flat, pairs)):
    setup(ax)
    for yr, c, ls in [(older, blue, "-"), (newer, green, "--")]:
        d = raw.get_group(key + yr).sort_values("IFIR_DAY")
        x = d.IFIR_DAY
        y = 100 * d.IFIR_RATE
        ax.plot(x, y, color=c, lw=1.65, ls=ls)
        if yr == newer:
            end = int(x.iloc[-1])
            ax.plot(end, y.iloc[-1], "o", color=c, ms=4)
            ax.annotate(
                f"day {end}",
                (end, y.iloc[-1]),
                xytext=(-3 if end > 85 else 4, -13 if end > 85 else 7),
                textcoords="offset points",
                ha="right" if end > 85 else "left",
                fontsize=8.2,
                color=green,
                bbox={
                    "facecolor": "white",
                    "alpha": 0.88,
                    "edgecolor": "none",
                    "pad": 0.45,
                },
            )
    ax.set_ylim(0, ax.get_ylim()[1] * 1.14)
    ax.set_title(
        f"{chr(65 + i)}   {title.replace('Consumer notebook · N. America', 'Consumer NB · N. America').replace('Business notebook · Brazil', 'Business NB · Brazil')}",
        loc="left",
        fontsize=9.9,
        fontweight="bold",
        pad=3,
    )
save(fig, "batch_histories.pdf")


def error_label(ax, d, key, first):
    observed = raw.get_group(key).set_index("IFIR_DAY").IFIR_RATE
    forecast = d.set_index("TIME_STEP").PREDICTED_IFIR_RATE
    paired = pd.concat(
        [observed.rename("actual"), forecast.rename("pred")], axis=1
    ).dropna()
    paired = paired[(paired.index >= first) & (paired.actual > 0)]
    assert len(paired) > 0
    score = 100 * ((paired.pred - paired.actual) / paired.actual).mean()
    ax.text(
        1,
        1.04,
        f"{score:+.1f}%",
        transform=ax.transAxes,
        va="bottom",
        ha="right",
        fontsize=9.3,
        color="#733a19",
    )


fig, axes = plt.subplots(4, 2, figsize=(6, 4.6), sharex=True, sharey="row")
fig.subplots_adjust(
    left=0.115, right=0.963, top=0.825, bottom=0.095, hspace=0.61, wspace=0.12
)
legend(
    fig,
    [line(blue), line(orange, "--"), Patch(color=shade)],
    ["Observed", "LightGBM", "Beyond last record"],
    1.008,
)
for j, (title, x) in enumerate(
    [("2021 · complete", 0.11), ("2025 · incomplete", 0.56)]
):
    fig.text(x, 0.9, title, fontsize=10.8, weight="bold")
for i, (title, key, older, newer) in enumerate(pairs):
    for j, yr in enumerate((older, newer)):
        ax = axes[i, j]
        setup(ax)
        d = lgb.get_group(key + yr).sort_values("TIME_STEP")
        obs = d.dropna(subset=["IFIR_RATE"])
        pred = d.dropna(subset=["PREDICTED_IFIR_RATE"])
        last = obs.TIME_STEP.max()
        if last < 120:
            ax.axvspan(last, 120, color=shade, zorder=-2, lw=0)
        ax.plot(obs.TIME_STEP, 100 * obs.IFIR_RATE, color=blue, lw=1.45)
        ax.plot(
            pred.TIME_STEP,
            100 * pred.PREDICTED_IFIR_RATE,
            color=orange,
            ls="--",
            lw=1.65,
        )
        date = pd.Timestamp(*yr, 1).strftime("%b")
        ax.set_title(
            (
                f"{chr(65 + i)}   "
                + ["Chromebook", "Desktop", "Consumer NB", "Business NB"][i]
                + f" · {date}"
                if j == 0
                else date
            ),
            loc="left",
            fontsize=9.4,
            weight="bold",
            pad=2,
        )
        error_label(ax, d, key + yr, 0)
    axes[i, 0].set_ylim(bottom=0)
save(fig, "batch_forecasts.pdf")
fig, axes = plt.subplots(3, 2, figsize=(6, 4.35), sharex=True, sharey=True)
fig.subplots_adjust(
    left=0.12, right=0.967, top=0.825, bottom=0.11, wspace=0.16, hspace=0.54
)
legend(fig, [line(blue), line(orange, "--")], ["Observed", "Model prediction"], 1.008)
for x, title in [(0.12, "Boosted trees"), (0.574, "Neural baselines")]:
    fig.text(x, 0.9, title, weight="bold", fontsize=10.6)
key = pairs[0][1] + pairs[0][2]
obs = raw.get_group(key).set_index("IFIR_DAY").sort_index().IFIR_RATE
models = [
    ("LightGBM", "LGB"),
    ("DeepAR", "DEEPAR"),
    ("XGBoost", "XGBoost"),
    ("TFT", "TFT"),
    ("CatBoost", "CAT"),
    ("TiDE", "TIDE"),
]
preds = {
    name: load(tag)
    .get_group(key)
    .set_index("TIME_STEP")
    .PREDICTED_IFIR_RATE.dropna()
    .sort_index()
    for name, tag in models
}
common = pd.concat([obs.rename("truth"), *preds.values()], axis=1, join="inner")
common = common[common.truth > 0]
assert list(common.index) == list(range(98, 121))
for ax, (name, _) in zip(axes.flat, models):
    p = preds[name]
    y = obs.loc[common.index]
    rpe = (100 * (p.loc[y.index] - y) / y).mean()
    ax.plot(obs.loc[85:].index, 100 * obs.loc[85:], color=blue, lw=1.7)
    ax.plot(p.index, 100 * p, color=orange, ls="--", lw=1.7)
    setup(ax, (85, 120), (85, 100, 120))
    ax.set_title(name, loc="left", weight="bold", fontsize=10, pad=3)
    ax.text(
        1,
        1.05,
        f"{rpe:+.1f}%",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        color="#733a19",
        fontsize=9.6,
    )
    print(name, rpe, p.min(), p.max())
save(fig, "model_comparison.pdf")
# The archived split counts in decreasing order, matching the original plot.
labels = [
    "Rate, lag 1",
    "Daily rate change",
    "Rate, lag 3",
    "Consumer channel",
    "Rate, lag 2",
    "Monitoring age",
    "Cohort year 2024",
    "Desktop unit",
    "Cumulative incidents",
    "Latin America",
    "Brazil",
    "Cohort month: May",
    "Cohort month: Nov.",
    "Cohort year 2022",
    "Cohort year 2023",
]
counts = [177, 68, 62, 48, 43, 33, 22, 20, 17, 11, 6, 5, 4, 4, 3]
fig, axes = plt.subplots(1, 2, figsize=(6, 1.85))
fig.subplots_adjust(left=0.218, right=0.995, top=0.97, bottom=0.15, wspace=1.05)
for ax, start, end in zip(axes, [0, 8], [8, 15]):
    vals = counts[start:end]
    yy = np.arange(len(vals))
    ax.barh(yy, vals, height=0.58, color=blue)
    ax.set_yticks(yy, labels[start:end], fontsize=8.7)
    ax.set_ylim(7.55, -0.6)
    ax.set_xlim(0, 205)
    ax.tick_params(length=0, pad=3)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.axvline(0, color="#9caaaf", lw=0.7)
    for y, v in zip(yy, vals):
        ax.text(v + 4, y, str(v), va="center", fontsize=8.8)
fig.text(0.5, 0.025, "Number of tree splits", ha="center", fontsize=9.6)
fig.savefig(out / "feature_split_counts.pdf", metadata={"CreationDate": None})
plt.close(fig)
