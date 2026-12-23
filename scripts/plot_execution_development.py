"""Plot only the published development aggregate CSV; no market data required."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    root=Path(__file__).resolve().parents[1]
    df=pd.read_csv(root/"results/execution_development/summary.csv")
    df=df[df.latency_ms==250].copy()
    labels=["Aggressive","Passive\ntrade-through","Passive\nat-touch queue","Hybrid"]
    modes=[("aggressive","through"),("passive","through"),("passive","at_touch"),("hybrid","through")]
    fig, axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax,taker,title in zip(axes,[0,10],["Before fees","After assumed fees"]):
        values=[]
        for mode,queue in modes:
            r=df[(df["mode"]==mode)&(df.queue==queue)&(df.taker_bps==taker)].iloc[0]
            values.append(r.net_usd/r.entry_notional_usd*1e4)
        x=np.arange(len(values))
        ax.bar(x,values,color=["#157f86" if v>=0 else "#b84941" for v in values],width=.62)
        ax.axhline(0,color="#5a6571",linewidth=.8)
        ax.set_xticks(x,labels,fontsize=9)
        ax.set_title(title,loc="left",fontweight="bold")
        ax.set_ylabel("P&L / entry notional (bps)")
        ax.grid(axis="y",alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
        for i,v in enumerate(values):
            ax.annotate(f"{v:+.2f}",(i,v),xytext=(0,4 if v>=0 else -4),textcoords="offset points",
                        ha="center",va="bottom" if v>=0 else "top",fontsize=9)
        ax.margins(y=.22)
    fig.suptitle("Predictive signals do not guarantee executable profit",fontweight="bold",fontsize=15)
    fig.text(.5,.005,"Six-hour training slice • 250 ms latency • right panel: 10 bps taker / 5 bps maker (hypothetical)",
             ha="center",fontsize=9,color="#53616d")
    fig.get_layout_engine().set(rect=(0,.055,1,.93))
    fig.savefig(root/"reports/figures/execution_development.png",dpi=180,facecolor="white")


if __name__=="__main__":
    main()
