"""Aggregate the published V0 trajectories. All group estimates weight seeds equally."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
old = here.parent/'2026-12-02-v0-cycle8-review'
vec = here.parent/'2026-12-02-v0-vector-phase-analysis'
cycles = pd.read_csv(old/'cycles.csv')
interval = pd.read_csv(old/'intervals.csv').query("grid == '20fs'")
for branch in ('down','up'):
    subset = interval[interval.branch == branch][['seed','cycle','center_T']].rename(columns={'center_T':branch+'_center'})
    cycles = cycles.merge(subset,on=['seed','cycle'],validate='one_to_one')
metrics = ['area','Mr_down','Mr_up','down_center','up_center','M_end_x','M_end_y','M_end']
phase = pd.read_csv(vec/'vector_phase.csv')
keys = ['mx','my','mz','perp','total','theta_deg']
seed_tables, ensemble_tables, phase_tables = [], [], []
for lo,hi in [(3,5),(6,8)]:
    w = '%d-%d'%(lo,hi)
    v = cycles[cycles.cycle.between(lo,hi)]
    assert len(v)==9 and v.groupby('seed').size().eq(3).all()
    win = v.groupby('seed')[metrics]
    m = win.mean()
    for metric in metrics:
        for seed in m.index:
            seed_tables.append(dict(window=w,seed=seed,metric=metric,mean=m.loc[seed,metric],
                                    within_cycle_sd=win.std().loc[seed,metric]))
        mean,sd,n = m[metric].mean(),m[metric].std(),len(m)
        half=t.ppf(.975,n-1)*sd/np.sqrt(n)
        ensemble_tables.append(dict(window=w,metric=metric,n_seeds=n,mean=mean,between_seed_sd=sd,
                                    se=sd/np.sqrt(n),t95_halfwidth=half,low=mean-half,high=mean+half))
    subset=phase[phase.cycle.between(lo,hi)]
    groups=subset.groupby(['seed','phase'])[keys]
    assert groups.size().eq(3).all()
    means=groups.mean()
    summary=means.groupby('phase').mean().add_suffix('_mean').join(means.groupby('phase').std().add_suffix('_between_sd'))
    summary=summary.join((groups.std()**2).groupby('phase').mean().pow(.5).add_suffix('_within_rms_sd'))
    assert len(summary)==1001
    phase_tables.append(summary.assign(window=w).reset_index())

s=pd.DataFrame(seed_tables)
e=pd.DataFrame(ensemble_tables)
p=pd.concat(phase_tables,ignore_index=True)
s.to_csv(here/'seed_window_metrics.csv',index=False)
e.to_csv(here/'ensemble_metrics.csv',index=False)
p.to_csv(here/'phase_ensemble.csv',index=False)

fig,axs=plt.subplots(1,2,figsize=(9,3.6),constrained_layout=True)
colors=['#175a83','#ae5425','#377a53']
for (seed,g),color in zip(cycles.groupby('seed'),colors):
    axs[0].plot(g.cycle,g.area/1000,'o-',ms=4,lw=1.2,color=color,label=str(seed))
    z=s[(s.seed==seed)&(s.metric=='area')]
    axs[1].plot([0,1],z['mean'].to_numpy()/1000,'o-',ms=4,color=color,lw=1)
for i,win in enumerate(['3-5','6-8']):
    row=e[(e.window==win)&(e.metric=='area')].iloc[0]
    axs[1].errorbar(i+.18,row['mean']/1000,yerr=row.t95_halfwidth/1000,fmt='s',c='black',
                    capsize=4,label='Seed mean, 95% t interval' if i==0 else None)
axs[0].set(xlabel='Cycle',ylabel='Loop area (1000 muB T)',xticks=range(1,9))
axs[0].legend(fontsize=7)
axs[1].set(xticks=[0,1],xticklabels=['Cycles 3-5','Cycles 6-8'],ylabel='Window mean area (1000 muB T)',xlim=(-.3,1.4))
axs[1].legend(fontsize=8)
for ax in axs:
    ax.grid(axis='y',alpha=.22)
fig.savefig(here/'v0-seed-uncertainty.png',dpi=170)
plt.close(fig)
