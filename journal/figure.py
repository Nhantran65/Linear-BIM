"""Render the empirical score decomposition from the saved aggregate results."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
data = json.loads((root/'calibrated.json').read_text())
ink,teal,rust = '#19344c','#00796e','#ad471e'
plt.rcParams.update({'pdf.fonttype':42,'font.size':10,'text.color':ink,'axes.labelcolor':ink})
fig,(ax,bx)=plt.subplots(1,2,figsize=(11.4,4.6),gridspec_kw={'width_ratios':[1,1.32]})
fig.subplots_adjust(left=.055,right=.985,top=.82,bottom=.22,wspace=.44)
fig.text(.035,.925,'What changes when two scorers disagree?',size=17,weight='bold')
ax.set_title('A   Same votes, different model errors',loc='left',fontsize=11,weight='bold')
bx.set_title('B   ISRUC-S1  ·  42 subjects  ·  6,337 disputed epochs',loc='left',fontsize=11,weight='bold')
for row,(label,probs) in enumerate([('Reference votes',[.5,.5,0]),('Outside the pair',[.3,.3,.4]),('Within-pair skew',[.8,.2,0])]):
    start=0
    y=2-row
    ax.text(0,y+.29,label,weight='bold',fontsize=10)
    for col,(name,p,c) in enumerate(zip(['N1','N2','Other'],probs,[ink,teal,rust])):
        if p:
            ax.barh(y,p,left=start,color=c,height=.43)
            ax.text(start+.5*p,y,f'{name} {p:.0%}',ha='center',va='center',fontsize=9,color='white')
        start+=p
ax.set(xlim=(0,1),ylim=(-.38,2.67))
ax.axis('off')
bx.axvline(0,color='#83909b',lw=1)
arms = ['u0','smooth','c0','t0','bfix']
for j,(key,color,label) in enumerate([('support',teal,'Mass on voted stages'),('balance',rust,'Allocation within set')]):
    for i,k in enumerate(arms):
        mean,l,h=data[k]['minus_b0_mean_lo_hi'][key]
        bx.errorbar(mean,4-i+.115*(1-2*j),xerr=[[mean-l],[h-mean]],fmt='o' if j==0 else 's',
                    color=color,capsize=3,label=label if i==0 else None)
bx.set(yticks=range(4,-1,-1),yticklabels=['Parent','3-epoch filter','Current only','BiGRU','Fixed poles'],
       xlabel='Comparator loss − BIM loss (nats per epoch)',ylim=(-.55,4.55))
bx.spines[['top','right','left']].set_visible(False)
bx.tick_params(axis='y',length=0)
bx.legend(loc='lower right',frameon=False,fontsize=9)
fig.text(.055,.055,'A uses illustrative probabilities.   B shows paired subject means and 95% bootstrap intervals after validation calibration.',fontsize=9)
for ext in ['png','pdf']:
    fig.savefig(root/f'partition.{ext}',dpi=180,bbox_inches='tight')
