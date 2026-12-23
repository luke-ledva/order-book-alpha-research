"""Render the frozen aggregate outputs; no raw data or test-set rerun."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'results/frozen_20261223'
F=ROOT/'reports/figures'
F.mkdir(exist_ok=True,parents=True)
h=pd.read_csv(P/'hypothesis_tests.csv'); m=pd.read_csv(P/'models.csv')
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,2,figsize=(10.7,4.3))
x=np.arange(3)
for j,(name,color) in enumerate([('obi1','#758b9b'),('obi5','#197f76'),('obi10','#243b64')]):
    d=h[(h.hypothesis=='H1')&(h.signal==name)]
    y=d.rho.to_numpy()
    axs[0].errorbar(x+(j-1)*.15,y,yerr=[y-d.ci_lo.to_numpy(),d.ci_hi.to_numpy()-y],fmt='o-',capsize=3,color=color,label=f'Depth {name[3:]}')
axs[0].set_xticks(x,['1 s','5 s','30 s']); axs[0].set_ylim(0,.48); axs[0].set_ylabel('Spearman rank correlation'); axs[0].set_title('A. Imbalance vs. future midpoint'); axs[0].legend(frameon=False)
d=m[m.model.str.startswith('model3')]; axs[1].bar(x-.18,100*d.accuracy,width=.36,color='#197f76',label='Tuned logistic model'); axs[1].bar(x+.18,100*d.majority_baseline,width=.36,color='#c4cbd0',label='Majority baseline'); axs[1].set_xticks(x,['1 s','5 s','30 s']); axs[1].set_ylabel('Conditional accuracy (%)'); axs[1].set_ylim(0,100); axs[1].set_title('B. Direction when midpoint changes'); axs[1].legend(frameon=False,loc='upper right',fontsize=9)
for i,(a,n) in enumerate(zip(d.accuracy,d.n)):
    axs[1].text(i-.18,a*100+2,f'{a*100:.1f}%',ha='center',fontsize=9)
fig.suptitle('BTC/USD order-book prediction — post-pilot chronological holdout',fontweight='bold')
fig.text(.5,.01,'Panel A: paired-time block bootstrap, 95% intervals. Panel B: non-tied, complete-case rows only; no execution claim.',ha='center',fontsize=9,color='#444444')
fig.tight_layout(rect=(0,.06,1,.93)); fig.savefig(F/'frozen_predictability.png',dpi=170,bbox_inches='tight'); plt.close(fig)
