"""Render thesis comparisons from aligned predictions and the recorded Lenovo IFIR."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

from batch_atlas import CHRONOS, COLORS, DISPLAY, FAMILIES, STYLES, collect
from fixed_origin import END, ORIGINS, ROOT, load_panel


OUT = ROOT / "docs/figures"
MODELS = [m for _, models in FAMILIES for m in models]
PRODUCTS = ["CHROMEBOOK", "COMMERCIAL NB", "CONSUMER NB", "GLOBAL DT", "SMB NB"]
PAIRS = [
    ("CHROMEBOOK", "COMMERCIAL", "AP", 10, 2),
    ("GLOBAL DT", "COMMERCIAL", "EMEA", 11, 3),
    ("CONSUMER NB", "CONSUMER", "NA", 10, 4),
    ("COMMERCIAL NB", "COMMERCIAL", "BRAZIL", 10, 5),
]


def label(model):
    if model in CHRONOS:
        return f"Chronos-2, {model}"
    if model.startswith(("TimesFM", "Chronos-3")):
        return model
    return DISPLAY.get(model, model)


def save(fig, name, png=False):
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    if png:
        fig.savefig(OUT / f"{name}.png", dpi=170)
    plt.close(fig)


def paths(panel, histories, meta, ids, headings):
    fig, axes = plt.subplots(len(FAMILIES), len(ids), figsize=(8.5, 8), sharex=True, squeeze=False)
    fig.subplots_adjust(left=.21, right=.99, bottom=.07, top=.90, wspace=.32, hspace=.42)
    for col, (batch, heading) in enumerate(zip(ids, headings)):
        block = panel.xs((batch, 51), level=("batch", "origin"))
        obs = histories.get_group(batch)
        series = obs.loc[obs.IFIR_DAY >= 40]
        info = meta.loc[batch]
        axes[0, col].set_title(f"{heading}\n{info.BU} · {info.GEO}\n{info.YEAR}-{info.MONTH:02d}", fontsize=8)
        for row, (family, names) in enumerate(FAMILIES):
            ax = axes[row,col]
            ax.axvspan(40, 51, color="#edf0f2")
            ax.axvline(51, color="#77838a", lw=.7)
            for j, name in enumerate(names):
                ax.plot([51, *block.index], 100*np.r_[block.origin_rate.iloc[0],block[name]],
                        color=COLORS[j], ls=STYLES[j], lw=1.3)
            ax.plot(series.IFIR_DAY, 100*series.IFIR_RATE, color="#101318", lw=1.55,
                    marker=".", markevery=7, ms=3.7, drawstyle="steps-post")
            ax.grid(axis="y", alpha=.14)
            ax.set_xlim(40,120)
            ax.tick_params(labelsize=7, pad=1)
            if col == 0:
                y = ax.get_position().y1
                fig.text(.008,y,family,weight="bold",fontsize=8,va="top")
                for j, name in enumerate(names):
                    yy=y-.022-.018*j
                    fig.add_artist(Line2D([.009,.035],[yy,yy], transform=fig.transFigure,
                                          color=COLORS[j],ls=STYLES[j],lw=1.5))
                    fig.text(.041, yy, DISPLAY.get(name,name), va="center",fontsize=7.6)
    fig.text(.01,.975,"●  Recorded IFIR",fontsize=10,weight="bold")
    fig.text(.22,.975,"Shading shows history through day 51. Forecasts start at the last recorded rate.",fontsize=8.5)
    fig.text(.22,.025,"Monitoring day                         Cumulative incidents per 100 devices · panel-specific vertical axes",fontsize=8)
    return fig


def comparison(scores, support):
    data = scores.join(support, on=["batch","origin"]).reset_index()
    data["absolute_error_sum"] = data.daily_mae * data.scored_days
    g = data.groupby(["model","origin"])
    daily = (g.absolute_error_sum.sum()/g.scored_days.sum()).unstack().loc[MODELS]/100
    end = g.day120_mae.mean().unstack().loc[MODELS]/100
    fig, axes = plt.subplots(1,2, figsize=(8.4,7),sharey=True,layout="constrained")
    for ax, frame, title in zip(axes,[daily,end],["All observed forecast days","Observed day-120 endpoints"]):
        rank = frame.rank()
        ax.imshow(rank, cmap="Blues_r", aspect="auto", vmin=-5,vmax=len(frame)+3)
        for i,j in np.ndindex(frame.shape):
            ax.text(j,i,f"{frame.iloc[i,j]:.5f}",ha="center",va="center",fontsize=7.7,
                    color="white" if rank.iloc[i,j] < 7 else "#142630")
        ax.set(xticks=range(4),xticklabels=ORIGINS,xlabel="Forecast issue day",title=title)
        for stop in np.cumsum([len(names) for _,names in FAMILIES])[:-1]:
            ax.axhline(stop-.5,color="white",lw=2)
    axes[0].set_yticks(range(len(MODELS)), [label(n) for n in MODELS],fontsize=8.1)
    save(fig,"chronos-comparison",True)
    for frame in (daily,end):
        print(frame.idxmin().to_dict(), frame.min().round(6).to_dict(), flush=True)


def paired_examples(panel, histories, meta):
    ids, origins, titles = [], [], []
    for product, channel, geo, old, new in PAIRS:
        for year, month in [(2021,old),(2025,new)]:
            batch = meta.index[(meta.BU==product)&(meta.SEGMENT2==channel)&(meta.GEO==geo)&
                               (meta.YEAR==year)&(meta.MONTH==month)].item()
            ids.append(batch)
            origins.append(51 if year==2021 else histories.get_group(batch).IFIR_DAY.max())
            titles.append(f"{product.replace('COMMERCIAL NB','Bus. NB').replace('CONSUMER NB','Cons. NB').title()}\n{geo} · {year}-{month:02d}")
    fig=plt.figure(figsize=(10.5,7.4))
    left, width = .211, .778
    for j,(batch,origin) in enumerate(zip(ids,origins)):
        ax=fig.add_axes([left + width*j/8 + .021, .832, width/8-.026, .107])
        obs=histories.get_group(batch)
        ax.plot(obs.IFIR_DAY,100*obs.IFIR_RATE,color="#101318",lw=1.5,drawstyle="steps-post")
        ax.axvline(origin,color="#186f90",ls="--",lw=1)
        ax.set(xlim=(0,120),xticks=[0,120],title=titles[j])
        ax.tick_params(labelsize=6,pad=1)
        ax.title.set_fontsize(6.7)
    desc=fig.add_axes([.018,.83,.17,.11]);desc.axis("off")
    desc.text(0,.55,"Recorded daily IFIR",weight="bold",fontsize=9)
    desc.text(0,.19,"Dashed line = issue day\nMonitoring days 0–120",fontsize=7.5)
    ax=fig.add_axes([left,.065,width,.69])
    values=[]
    for batch,origin in zip(ids,origins):
        r=panel.loc[(batch,origin,END)]
        values.append(100*r[["actual",*MODELS]].to_numpy())
    values=np.array(values).T
    ax.set(xlim=(-.5,7.5),ylim=(len(values)-.5,-.5))
    ax.set_yticks(range(len(values)),["Recorded day 120",*[label(n) for n in MODELS]],fontsize=8)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_xticks(range(8),[f"{meta.loc[b,'YEAR']}-{meta.loc[b,'MONTH']:02d}\nissue {o}" for b,o in zip(ids,origins)],fontsize=7)
    ax.xaxis.tick_top()
    ax.axhspan(-.5,.5,color="#203744")
    for i,j in np.ndindex(values.shape):
        v=values[i,j]
        ax.text(j,i,"—" if np.isnan(v) else f"{v:.3f}",ha="center",va="center",fontsize=7.6,
                color="white" if i==0 else "#132f42",weight="bold" if i==0 else "normal")
    for stop in np.cumsum([len(names) for _,names in FAMILIES])[:-1]:
        ax.axhline(stop+.5,color="#78909d",lw=.6)
    fig.supxlabel("Cumulative incidents per 100 devices     ·     —  day-120 outcome unavailable",fontsize=9)
    save(fig,"forecast-example",True)


def volume_comparison(scores, meta, completed):
    errors = scores.xs(51, level="origin").daily_mae.unstack().loc[completed, MODELS]
    volumes = meta.loc[completed, "VOLUME"]
    fig, axes = plt.subplots(1, 3, sharey=True, sharex=True, figsize=(9, 6.2), layout="constrained")
    for ax, (title, mask) in zip(axes, [("1–100 devices", volumes <= 100),
                                        ("101–1,000 devices", volumes.between(101,1000)),
                                        ("Over 1,000 devices", volumes > 1000)]):
        quantiles = errors[mask].quantile([.5,.9])
        for i, name in enumerate(MODELS):
            a,b = quantiles[name]
            ax.plot([a,b],[i,i],color="#9aaab1")
            ax.plot(a,i,"o",color=COLORS[0],ms=4)
            ax.plot(b,i,"|",color=COLORS[1],ms=8)
        ax.set_title(f"{title}\n{mask.sum():,} batches",fontsize=9)
        ax.set_xscale("symlog",linthresh=.01)
        ax.set_xticks([0,.01,.1,1,10,100],["0",".01",".1","1","10","100"],fontsize=7)
        ax.grid(axis="x",alpha=.18)
    axes[0].set_yticks(range(len(MODELS)),[label(n) for n in MODELS],fontsize=8)
    axes[0].invert_yaxis()
    fig.supxlabel("Day-51 path MAE per 100 devices   ● median    | 90th percentile",fontsize=9)
    save(fig,"increment-volume")


def main():
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
    panel,scores,support=collect()
    raw,meta=load_panel()
    histories=raw.groupby("batch")
    comparison(scores,support)
    paired_examples(panel,histories,meta)
    end=panel.xs((51,END),level=("origin","day")).dropna(subset="actual").join(meta)
    volume_comparison(scores,meta,end.index)
    end["error"]=(end.PooledAgeProfile-end.actual).abs()
    def ranked(frame):
        order=frame.sort_values(["error","batch"]).index
        return [order[int(np.floor(q*(len(order)-1)+.5))] for q in (.1,.5,.9)]
    old=end.query('BU=="CHROMEBOOK" and SEGMENT2=="COMMERCIAL" and GEO=="AP" and YEAR==2021 and MONTH==10').index.item()
    flat=end[end.actual.eq(end.origin_rate)].sort_values(["error","batch"])
    save(paths(panel,histories,meta,[old,flat.index[(len(flat)-1)//2]],["Rising observed rate","Flat observed rate"]),"increment-contrast",True)
    titles=["10th percentile","50th percentile","90th percentile"]
    save(paths(panel,histories,meta,ranked(end),titles),"chronos-batches")
    with PdfPages(OUT/"increment-gallery.pdf", metadata={"CreationDate":None}) as pdf:
        for i,product in enumerate(PRODUCTS):
            fig=paths(panel,histories,meta,ranked(end[end.BU==product]),titles)
            pdf.savefig(fig)
            if i==0:
                fig.savefig(OUT/"increment-gallery.png",dpi=170)
            plt.close(fig)


if __name__=="__main__":
    main()
