"""Draw the observed batch histories used in the Lenovo chapter."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

root = Path(__file__).resolve().parents[1]
out = root / "docs/figures"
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
    ["2021 batch (complete)", "2025 batch (incomplete)"],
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
