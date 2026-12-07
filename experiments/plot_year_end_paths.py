"""Reproduce Figure 6.3 from the validation-selected models at seed 42."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from fixed_origin import END, ROOT, load_panel, run_year

MODELS = {
    "CatBoost": ("#0072b2", "-"),
    "XGBoost": ("#009e73", "--"),
    "LightGBM": ("#56a8cd", "-."),
    "DeepAR": ("#cf5300", "-"),
    "TFT": ("#aa4488", "--"),
    "TiDE": ("#986400", "-."),
}
REFERENCE = ROOT / "docs/reference/year_end"


def reproduced_paths(raw, meta):
    trials = pd.read_csv(REFERENCE / "tuning.csv", float_precision="round_trip")
    saved = pd.read_parquet(REFERENCE / "endpoints.parquet")
    series = {}
    for model in MODELS:
        row, = trials.query(
            "phase == 'validation' and selected and seed == 42 and model == @model"
        ).itertuples()
        parameters = {"learning_rate": row.learning_rate}
        for key in ("max_depth", "n_estimators", "hidden_size", "lstm_n_layers",
                    "n_head", "decoder_output_dim"):
            if pd.notna(getattr(row, key)):
                parameters[key] = int(getattr(row, key))
        settings = ({"tree_settings": parameters} if pd.isna(row.steps)
                    else {"neural_settings": parameters})
        frame, _, _ = run_year(raw, meta, 2024, [model],
                               0 if pd.isna(row.steps) else int(row.steps),
                               base_seed=42, year_end=True, **settings)
        expected = saved.query("seed == 42 and model == @model").set_index(["batch", "origin"])
        end = frame.query("day == @END").set_index(["batch", "origin"])
        pd.testing.assert_index_equal(end.index, expected.index)
        np.testing.assert_allclose(end[model], expected.forecast, rtol=1e-8, atol=1e-12)
        series[model] = frame.set_index(["batch", "origin", "day"])[model]
    return pd.DataFrame(series)


def main():
    raw, meta = load_panel()
    paths = reproduced_paths(raw, meta)
    truth = raw.set_index(["batch", "IFIR_DAY"]).IFIR_RATE.mul(100)
    fig, axes = plt.subplots(3, 4, figsize=(8.2, 5.5), sharex=True)
    for col, (origin, month) in enumerate(zip((92, 61, 31, 0), ("Sept", "Oct", "Nov", "Dec"))):
        forecasts = paths.xs(origin, level="origin")
        endpoints = truth.xs(END, level="IFIR_DAY").loc[forecasts.index.unique("batch")].sort_index()
        used = set()
        # Choose the median first to retain the four examples in Figure 6.4.
        for row, quantile in ((1, .5), (0, .25), (2, .75)):
            batch = (endpoints.drop(index=list(used)) - endpoints.quantile(quantile)).abs().idxmin()
            used.add(batch)
            ax = axes[row, col]
            actual = truth.loc[batch].sort_index()
            ax.axvspan(origin, END, color="#eff3f6")
            ax.axvline(origin, color="#7a8791", lw=.8, ls=":")
            for model, (color, style) in MODELS.items():
                forecast = forecasts.loc[batch, model].mul(100)
                ax.plot([origin, *forecast.index], [actual.loc[origin], *forecast],
                        color=color, ls=style, lw=1.35)
            ax.step(actual.index, actual, where="post", color="#111111", lw=1.8)
            ax.set_title(f"{month} · Batch {batch}", fontsize=10, loc="left")
            ax.set(xlim=(-2, 122), xticks=(0, 60, 120), ylim=(0, None))
            ax.yaxis.set_major_locator(MaxNLocator(3))
            ax.tick_params(labelsize=8, length=2.5)
            ax.spines[["top", "right"]].set_visible(False)
    handles = [Line2D([], [], color="#111111", lw=2, label="Recorded IFIR")]
    handles.extend(Line2D([], [], color=color, ls=style, label=model)
                   for model, (color, style) in MODELS.items())
    fig.legend(handles=handles, loc="upper center", ncol=7, frameon=False,
               fontsize=9, columnspacing=.95, handlelength=1.8)
    fig.supxlabel("Monitoring day", fontsize=10, y=.015)
    fig.supylabel("Incidents per 100 devices", fontsize=10, x=.005)
    fig.subplots_adjust(top=.875, left=.075, bottom=.10, right=.988, wspace=.31, hspace=.48)
    fig.savefig(ROOT / "docs/figures/year_end_rq1.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
