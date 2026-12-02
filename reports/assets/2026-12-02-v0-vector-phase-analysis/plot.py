"""Render figures from audited summary tables. Uses pandas, NumPy and matplotlib."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SEEDS = [913731, 923731, 933731]
WINDOWS = ["3-5", "6-8"]
COLORS = ["#b35520", "#166687"]


def save(fig, name):
    fig.savefig(HERE/name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def curves():
    stats = pd.read_csv(HERE/"phase_statistics.csv")
    keys = [("mz","$M_z/M_s$"), ("perp","$M_\\perp/M_s$"),
            ("total","$|M|/M_s$"), ("theta_deg","$\\theta$ (deg)")]
    fig, axs = plt.subplots(4, 3, figsize=(12,9), sharex=True, sharey="row", constrained_layout=True)
    for j, seed in enumerate(SEEDS):
        axs[0,j].set_title("Seed %d" % seed)
        for color,win in zip(COLORS, WINDOWS):
            g = stats[(stats.seed==seed)&(stats.window==win)]
            x = g.phase.to_numpy()
            for i,(key,label) in enumerate(keys):
                y = g[key+"_mean"].to_numpy()
                sd = g[key+"_sd"].to_numpy()
                ax=axs[i,j]
                ax.fill_between(x,y-sd,y+sd,color=color,alpha=.17,linewidth=0)
                ax.plot(x,y,color=color,lw=1.05,label="Cycles "+win)
                ax.grid(axis="y",alpha=.20)
                if j==0:
                    ax.set_ylabel(label)
        axs[-1,j].set_xlabel("Drive phase")
        axs[-1,j].set(xticks=[0,.25,.5,.75,1],xlim=(0,1))
    axs[0,0].legend(fontsize=8,loc="lower left")
    for ax in axs[2]:
        ax.ticklabel_format(useOffset=False,axis="y")
    save(fig,"phase-response.png")


def azimuth():
    data=pd.read_csv(HERE/"phi_distribution.csv")
    fig,axs=plt.subplots(2,3,figsize=(11,5),sharex=True,sharey=True,constrained_layout=True)
    maximum=data.probability.max()
    for j,seed in enumerate(SEEDS):
        for i,window in enumerate(WINDOWS):
            df=data[(data.seed==seed)&(data.window==window)]
            z=df.pivot(index="angle_lo",columns="phase_start",values="probability").to_numpy()
            ax=axs[i,j]
            im=ax.pcolormesh(np.linspace(0,1,41),np.linspace(-180,180,13),z,
                             cmap="cividis",vmin=0,vmax=maximum,shading="flat")
            ax.set(yticks=[-180,-90,0,90,180],xticks=[0,.25,.5,.75,1])
            if i==0:
                ax.set_title("Seed %d" % seed)
            else:
                ax.set_xlabel("Drive phase")
            if j==0:
                ax.set_ylabel("Cycles "+window+"\nAzimuth (deg)")
    fig.colorbar(im,ax=axs,label="Fraction in 30-degree sector",shrink=.8)
    save(fig,"azimuth-distribution.png")


def example():
    df=pd.read_csv(HERE/"reversal_example.csv")
    wide=df[df.view=="rotation"]
    near=df[df.view=="recrossing"]
    fig,axs=plt.subplots(2,2,figsize=(10,6),constrained_layout=True)
    ax=axs[0,0]
    for key,label,color in [("mz","Longitudinal","#176881"),("perp","Transverse","#aa5126"),
                            ("total","Magnitude","#333333")]:
        ax.plot(wide.relative_ps,wide[key],label=label,color=color,lw=1.25)
    ax.set(ylabel="Moment / $M_s$",title="Rotation through the transverse plane")
    ax.legend(fontsize=8)
    axs[1,0].plot(wide.relative_ps,wide.theta_deg,color="#176881")
    axs[1,0].set(ylabel="Polar angle (deg)",yticks=[0,45,90,135,180])
    axs[0,1].plot(near.relative_ps,near.mz,color="#176881",lw=.8)
    axs[0,1].axhline(0,color="#444444",lw=.7)
    axs[0,1].set(title="Individual 0.2 fs samples",ylabel="$M_z/M_s$")
    axs[1,1].plot(near.relative_ps,near.phi_deg,color="#aa5126",lw=.8)
    axs[1,1].set_ylabel("Azimuth (deg)")
    for ax in axs[1]:
        ax.set_xlabel("Time from first crossing (ps)")
    for ax in axs.flat:
        ax.grid(axis="y",alpha=.2)
    save(fig,"rotation-and-recrossing.png")


if __name__=="__main__":
    curves()
    azimuth()
    example()
