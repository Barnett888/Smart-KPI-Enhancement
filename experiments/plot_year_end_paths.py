"""Plot fixed-age daily forecasts and complete recorded trajectories for three held-out batches."""
from calendar import month_name

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from forecast_panel import COMPARISON_AGES, END, ROOT, load_panel, year_end_cases

CACHE = ROOT / ".cache/year-end/fixed-ages"
REFERENCE = ROOT / "docs/reference/year_end"
MODELS = {
    "CatBoost": ("CatBoost", "#0072b2", "-", "o"),
    "XGBoost": ("XGBoost", "#d5372f", "--", "s"),
    "LightGBM": ("LightGBM", "#538529", "-.", "^"),
    "DeepAR": ("DeepAR", "#8f55ab", ":", "D"),
    "TFT": ("TFT", "#93602f", "--", "v"),
    "TiDE": ("TiDE", "#627582", "-.", "x"),
    "Chronos-2, zero-shot": ("Chronos-2", "#00a5c8", "--", "P"),
    "Chronos-3 Small, text": ("Chronos-3 (text)", "#d01a85", "-", "d"),
    "TimesFM 2.5, zero-shot": ("TimesFM 2.5 ZS", "#ed9200", "-.", ">"),
    "Pooled increments": ("Pooled increments", "#008466", "-", "<"),
}
INK = "#152331"


def load_paths():
    reference = pd.read_parquet(REFERENCE / "fixed_age_endpoints.parquet")
    frames = {}
    for model in MODELS:
        seed = 0 if model == "Pooled increments" else 42
        saved = reference.query("model == @model and seed == @seed").set_index(["batch", "origin", "day"])
        forecast = pd.read_parquet(CACHE / f"{model}_paths.parquet").set_index(
            ["batch", "origin", "day"]).forecast.sort_index()
        if not forecast.index.is_unique:
            raise ValueError(f"Duplicate {model} forecast keys")
        sizes = forecast.groupby(level=["batch", "origin"]).size()
        np.testing.assert_array_equal(sizes, END - sizes.index.get_level_values("origin"))
        endpoints = forecast.loc[forecast.index.get_level_values("day") == END]
        np.testing.assert_array_equal(endpoints.index, saved.sort_index().index)
        np.testing.assert_allclose(endpoints, saved.sort_index().forecast, atol=1e-10, rtol=1e-7)
        frames[model] = forecast
    result = pd.DataFrame(frames)
    if not np.isfinite(result).all().all():
        raise ValueError("Incomplete forecast paths")
    return result.mul(100)


def main():
    raw, meta = load_panel()
    paths = load_paths()
    truth = raw.pivot(index="IFIR_DAY", columns="batch", values="IFIR_RATE").mul(100)
    cases = year_end_cases(raw[raw.YEAR == 2024], 2024)
    batches = []
    for month in (9, 10, 11):
        ids = cases.loc[cases.batch.map(meta.MONTH) == month, "batch"]
        endpoints = truth.loc[END, ids].sort_index()
        batches.append((endpoints - endpoints.median()).abs().idxmin())

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(4, 3, figsize=(7.8, 7.4))
    for col, batch in enumerate(batches):
        observed = truth[batch].loc[:END]
        sample = paths.loc[batch]
        ceiling = max(sample.max().max(), observed.max()) * 1.07
        product = meta.loc[batch]
        bu = product.BU.title().replace(" Nb", " notebook").replace(" Dt", " desktop")
        title = (f"{month_name[product.MONTH]} {product.YEAR}\n{bu}\n"
                 f"{product.SEGMENT2.title()} channel · {product.GEO}")
        axes[0, col].set_title(title, color=INK, fontsize=9.7, linespacing=1.2, pad=8)
        for row, age in enumerate((*COMPARISON_AGES, END)):
            ax = axes[row, col]
            final = age == END
            ax.set_facecolor("#f2f6fa" if final else "white")
            ax.set_axisbelow(True)
            ax.grid(axis="y", lw=.55, color="#d7e1e8")
            ax.set_ylim(0, ceiling)
            ax.yaxis.set_major_locator(MaxNLocator(3, min_n_ticks=2))
            ax.spines[["top", "right"]].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color("#a6b3be")
            ax.tick_params(length=2, labelsize=8, pad=2)
            ax.set(xlim=(-1, 122), xticks=(0, 30, 60, 90, 120))
            ax.step(observed.index, observed, where="post", lw=2, color=INK, zorder=5)
            if final:
                ax.plot(END, observed.loc[END], "o", ms=4, color=INK, zorder=6)
                ax.annotate(f"{observed.loc[END]:.3f}", (END, observed.loc[END]),
                            xytext=(-3, 6), textcoords="offset points", ha="right",
                            color=INK, fontsize=8.5, weight="bold")
            else:
                ax.axvspan(age, END, color="#eef3f7", zorder=0)
                ax.axvline(age, color="#77899a", ls=":", lw=.9)
                for i, (model, (_, color, style, marker)) in enumerate(MODELS.items()):
                    values = sample.loc[age, model]
                    ax.plot([age, *values.index], [observed.loc[age], *values],
                            color=color, ls=style, lw=1.25, marker=marker, ms=2.9,
                            markevery=(2 + i, 19), markeredgewidth=.6)
            if col == 0:
                ax.set_ylabel("Complete\nrecord" if final else f"Issued\nday {age}",
                              fontsize=9, weight="bold")
    handles = [Line2D([], [], color=INK, lw=2.3, label="Recorded IFIR")]
    handles += [Line2D([], [], color=c, ls=s, lw=1.55, marker=m, ms=3.4, label=label) for label,c,s,m in MODELS.values()]
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, fontsize=8.9,
               columnspacing=1.15, handlelength=2.0, handletextpad=.45)
    fig.supxlabel("Monitoring day", fontsize=10, y=.018)
    fig.subplots_adjust(left=.098, right=.985, bottom=.074, top=.807, hspace=.38, wspace=.26)
    fig.savefig(ROOT / "docs/figures/year_end_rq1.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
