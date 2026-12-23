"""Create the comparison figure using scores and the verified familiar risks."""
from pathlib import Path
import csv, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.patches import Rectangle
root=Path(__file__).resolve().parent
with (root/'scores.csv').open() as f: rows=list(csv.DictReader(f))
values=[0,-1,1,-2,2,3]
labels=['0','−1','+1','−2','+2','+3']
ink='#172D40'
blue='#166C67'
matplotlib.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,'axes.labelcolor':ink,
                             'xtick.color':ink,'ytick.color':ink,'pdf.fonttype':42,'svg.fonttype':'none'})
fig=plt.figure(figsize=(11.4,7.55),facecolor='white')
fig.text(.055,.952,'Both policies revealed the clock network',weight='bold',size=21)
fig.text(.055,.905,'Neither passed the 3-point test on any of the 31 held-out interventions.',size=14)
cmap=LinearSegmentedColormap.from_list('heat',['#fff3de','#fee1ad','#fcb875','#e97848','#be4d36','#952e3a','#611837'])
norm=Normalize(0,65)
for left,k,title in [(.100,'ward','WardPFN'),(.571,'qwen','Qwen2.5-14B')]:
    ax=fig.add_axes([left,.295,.364,.55])
    fam=json.loads((root/'results'/k/'job'/'gate.json').read_text())['in_family']
    grid={tuple(r['shift']):(max(r['regret'])*100,'familiar') for r in fam}
    grid.update({(int(r['X_shift']),int(r['Y_shift'])):(float(r['direct_max_excess_pp']),r['group']) for r in rows if r['agent']==k})
    assert len(grid)==36
    for ix,x in enumerate(values):
        for iy,y in enumerate(values):
            val,kind=grid[x,y]
            known=kind=='familiar'
            ax.add_patch(Rectangle((ix-.49,iy-.49),.98,.98,facecolor='#d4eee8' if known else cmap(norm(val)),ec='white',lw=.9))
            ax.text(ix,iy,'<0.1' if known else f'{val:.1f}',ha='center',va='center',size=11.5,
                    color=blue if known else ('white' if val>32 else ink), weight='medium' if not known else 'bold')
    ax.add_patch(Rectangle((.515,.515),1.97,1.97,facecolor='none',edgecolor=ink,lw=1.8))
    ax.set_xlim(-.5,5.5);ax.set_ylim(5.5,-.5)
    ax.set_xticks(range(6),labels);ax.set_yticks(range(6),labels)
    ax.tick_params(length=0,pad=7)
    ax.set_xlabel('Change to clock X',labelpad=7);ax.set_ylabel('Change to clock Y',labelpad=7)
    ax.spines[:].set_visible(False)
    ax.set_title(title,size=14,weight='bold',pad=7)
fig.text(.055,.170,'Each cell shows the largest error above Bayes across seven questions, in percentage points.',size=11.5)
fig.text(.055,.129,'Green cells were familiar. The outlined four combine familiar changes. The other 27 use new magnitudes.',size=10.6)
bar=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=fig.add_axes([.055,.069,.88,.021]),orientation='horizontal',ticks=[0,10,20,30,40,50,60,65])
bar.ax.tick_params(length=0,labelsize=10);bar.outline.set_visible(False)
for suffix in ['png','pdf']:
    fig.savefig(root/('transfer.'+suffix),dpi=200)

