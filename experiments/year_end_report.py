"""Verify and summarize the December 31 snapshot on the common held-out endpoints."""
from calendar import month_name

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fixed_origin import END, NEURAL_MODELS, ROOT, TREE_MODELS, load_panel, run_year, year_end_cases

CACHE = ROOT / ".cache/year-end"
OUT = ROOT / "docs/reference/year_end"
FOUNDATIONS = [f"{model}, {setting}" for model in ("Chronos-2", "TimesFM 2.5")
               for setting in ("zero-shot", "10%", "50%", "100%")]
FOUNDATIONS += [f"Chronos-3 Small, {mode}" for mode in ("zero-shot", "matched", "text")]
SEEDS = (17, 42, 73)


def draw_histories(raw, cases, year, products, filename):
    """Use one real series per panel, selected by metadata alone."""
    fig, axes = plt.subplots(1, len(products), figsize=(6.3, 2.1), layout="constrained")
    for ax, (bu, age, title) in zip(axes, products):
        subset = raw.loc[(raw.YEAR == year) & (raw.BU == bu)
                         & raw.batch.isin(cases.loc[cases.origin == age, "batch"])]
        key = subset.batch.min()
        batch = subset.loc[subset.batch == key].set_index("IFIR_DAY")
        if title is None:
            fields = batch.loc[0]
            bu = fields.BU.title().replace(" Nb", " notebook").replace(" Dt", " desktop")
            title = (f"{month_name[fields.MONTH]} {fields.YEAR}\n{bu}\n"
                     f"{fields.SEGMENT2.title()} channel\nRegion: {fields.GEO}")
        y = batch.IFIR_RATE * 100
        ax.step(y.loc[:age].index, y.loc[:age], where="post", color="#154b89", lw=1.6)
        ax.step(y.loc[age:].index, y.loc[age:], where="post", color="#ad5d25", ls="--", lw=1.1)
        ax.plot(age, y.loc[age], "o", ms=4, color="#154b89")
        ax.plot(END, y.loc[END], "D", ms=4, color="#ad5d25")
        ax.set(title=title, xlabel="Monitoring day", xlim=(-3, 124), xticks=[0,60,120])
        ax.title.set_fontsize(9)
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", alpha=.18)
    axes[0].set_ylabel("Incidents per 100 devices", fontsize=8)
    fig.savefig(ROOT / "docs/figures" / filename)
    plt.close(fig)


def draw_task_examples(raw, cases):
    products = [("COMMERCIAL NB", 92, None), ("CONSUMER NB", 61, None),
                ("GLOBAL DT", 31, None), ("CHROMEBOOK", 0, None)]
    draw_histories(raw, cases, 2024, products, "year_end_task.pdf")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw, meta = load_panel()
    val = year_end_cases(raw[raw.YEAR == 2022], 2022)
    test = year_end_cases(raw[raw.YEAR == 2024], 2024)
    truth = raw[raw.IFIR_DAY.eq(END)].set_index("batch").loc[test.batch, "IFIR_RATE"]
    anchors = raw[raw.report_date.eq("2024-12-31")].set_index("batch").loc[test.batch,"IFIR_RATE"]
    model = "Pooled increments"
    paths, _, _ = run_year(raw, meta, 2024, ["PooledAgeProfile"], 0, year_end=True)
    pooled = paths[paths.day.eq(END)].rename(columns={"PooledAgeProfile":"forecast"})
    frames = [pooled.assign(model=model, seed=0)]
    trials = []
    for name in TREE_MODELS + NEURAL_MODELS:
        study_file = f"tree_{name}" if name in TREE_MODELS else name
        record = pd.read_csv(CACHE / f"{study_file}.csv")
        v, t = record[record.phase.eq("validation")], record[record.phase.eq("test")]
        assert len(v) == 45 and v.trial.nunique() == 15
        assert v.rows.eq(len(val)).all() and t.rows.eq(len(test)).all()
        assert v.groupby("trial").seed.apply(lambda x: set(x) == set(SEEDS)).all()
        best = v.groupby("trial").mae.mean().idxmin()
        assert set(v.loc[v.selected,"trial"]) == {best}
        assert set(t.loc[t.selected,"seed"]) == set(SEEDS)
        trials.append(record)
    for name in [*TREE_MODELS, *NEURAL_MODELS, *FOUNDATIONS]:
        stem = "tree_" + name if name in TREE_MODELS else name
        for seed in SEEDS:
            frames.append(pd.read_csv(CACHE / f"{stem}_endpoints_{seed}.csv"))
    cols = ["model","seed","batch","origin","origin_rate","day","actual","forecast"]
    data = pd.concat(frames, ignore_index=True)[cols].sort_values(["model","seed","batch"])
    scores = []
    for (name, seed), g in data.groupby(["model","seed"]):
        np.testing.assert_array_equal(g.batch, test.batch)
        np.testing.assert_array_equal(g.origin, test.origin)
        np.testing.assert_allclose(g.actual, truth, atol=1e-14, rtol=0)
        np.testing.assert_allclose(g.origin_rate, anchors, atol=1e-14, rtol=0)
        assert g.day.eq(END).all() and np.isfinite(g.forecast).all()
        assert (g.forecast + 1e-12 >= g.origin_rate).all()
        e = g.forecast - g.actual
        mse = e.pow(2).mean()
        scores.append(dict(model=name,seed=seed,batches=len(g),positive=int(g.actual.gt(0).sum()),
                           mae=e.abs().mean(),mse=mse,r2=1-mse/g.actual.var(ddof=0),
                           signed_rpe=100*(e/g.actual.where(g.actual>0)).mean()))
    trials = pd.concat(trials, ignore_index=True)
    per_seed = pd.DataFrame(scores)
    selected = trials.query("selected and phase=='test'").merge(per_seed,on=["model","seed"],validate="one_to_one")
    for col in ["mae","mse","r2","signed_rpe"]:
        np.testing.assert_allclose(selected[col+"_x"],selected[col+"_y"],rtol=1e-8,atol=1e-12)
    trials.to_csv(OUT / "tuning.csv", index=False)
    data.to_parquet(OUT / "endpoints.parquet",index=False)
    per_seed.to_csv(OUT / "metrics_by_seed.csv",index=False)
    result = per_seed.groupby("model")[["mae","mse","r2","signed_rpe"]].mean().sort_values("mae")
    result.to_csv(OUT / "metrics.csv")
    print(result.to_string())
    draw_task_examples(raw, test)
    draw_histories(raw,test,2024,[("CHROMEBOOK",92,"Chromebooks"),("GLOBAL DT",61,"Desktops"),
                                  ("CONSUMER NB",31,"Consumer"),("COMMERCIAL NB",0,"Commercial")],"year_end_contexts.pdf")
    fig,ax=plt.subplots(figsize=(6,4.6),layout="constrained")
    for i,(name,row) in enumerate(result.iterrows()):
        ax.scatter(row.mae*100,i,color="#215889",s=24,zorder=2)
    ax.set(yticks=range(len(result)),yticklabels=result.index,xlabel="Day-120 MAE (incidents per 100 devices)")
    ax.invert_yaxis()
    ax.tick_params(labelsize=8)
    ax.spines[["right","top"]].set_visible(False)
    ax.grid(axis="x",alpha=.2)
    fig.savefig(ROOT/"docs/figures/year_end_accuracy.pdf")
    plt.close(fig)

    # One observed endpoint per month, selected independently of model errors.
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 4.6), sharey=True, layout="constrained")
    display = data[data.seed.isin([0,42])]
    for ax, age, month in zip(axes, [92,61,31,0], ["September","October","November","December"]):
        rates = truth.loc[test.loc[test.origin.eq(age),"batch"]]
        batch = (rates - rates.median()).abs().idxmin()
        g = display[display.batch.eq(batch)].set_index("model").loc[result.index]
        observed = g.actual.iloc[0] * 100
        ax.axvline(observed,color="#17232b",lw=2,label="Recorded")
        ax.scatter(100*g.forecast, np.arange(len(g)),s=16,color="#007987",zorder=3)
        ax.set_title(f"{month}\nBatch {batch}",fontsize=8)
        ax.grid(axis="y",alpha=.15)
        ax.tick_params(labelsize=7)
        ax.spines[["right","top"]].set_visible(False)
    axes[0].set_yticks(np.arange(len(result)),result.index)
    axes[0].invert_yaxis()
    fig.supxlabel("Day-120 incidents per 100 devices",fontsize=9)
    fig.savefig(ROOT/"docs/figures/year_end_predictions.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
