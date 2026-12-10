"""Regenerate compact quantitative figures from the included result data."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib.patches import Patch
from section_raster import material_mask
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/figures';OUT.mkdir(exist_ok=True)
cases=json.loads((ROOT/'results/bosch_cases.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
for ax,selection,title in [(axes[0],cases[:4]+cases[-1:],'10-cycle numerical sensitivities'),(axes[1],cases[4:7],'30-cycle passivation comparison')]:
 names=[r['case'] for r in selection];depth=[r['depth_um'] for r in selection]
 ax.bar(names,depth,color='#177fba');ax.set_ylabel('Maximum Si depth (µm)');ax.set_title(title)
 ax.tick_params(axis='x',labelrotation=30);ax.set_ylim(0,max(depth)*1.2)
 for j,d in enumerate(depth):ax.text(j,d+.03*max(depth),f'{d:.3f}',ha='center',fontsize=9)
fig.savefig(OUT/'depth_comparison.png',dpi=170);plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(9,7),sharex=True,sharey=True,layout='constrained')
colors=['#f7f8fa','#97abb9','#f1b44c','#d86abb'];cmap=ListedColormap(colors)
for ax,name,label in zip(axes,['deep_dep3','deep_base','deep_dep7'],['3 s','5 s','7 s']):
 # Keep the raster domain inside the reflective cell: section curves terminate
 # at x=+/-1.75 and must reach the clipped domain boundary to bound solid faces.
 s=json.loads((ROOT/f'results/sections/{name}.json').read_text());xs=np.linspace(-1.7,1.7,240);zs=np.linspace(-41,2.2,1100)
 values=np.zeros((len(zs),len(xs)),int)
 for k,material in enumerate(['Si','Mask','Polymer'],1):values[material_mask(s['slices'][material],xs,zs)]=k
 ax.imshow(values,origin='lower',extent=[xs.min(),xs.max(),zs.min(),zs.max()],aspect='auto',interpolation='nearest',cmap=cmap,norm=BoundaryNorm(np.arange(-.5,4.5),4))
 ax.set_title(f'Passivation {label}\nDepth {s["metrics"]["deepest_Si_um"]:.3f} µm');ax.set_xlabel('x (µm)')
axes[0].set_ylabel('z (µm), initial Si surface = 0')
fig.legend(handles=[Patch(facecolor=c,label=n) for c,n in zip(colors,['Void','Si','Mask','Polymer'])],loc='outside lower center',ncol=4)
fig.suptitle('Computed y = 0 cuts through 3D Bosch geometry\n30 cycles; 11 s etch/cycle; 25 nm grid; aspect ratio stretched for inspection',fontsize=11)
fig.savefig(OUT/'computed_sections.png',dpi=170);plt.close(fig)
print('Regenerated depth_comparison.png and computed_sections.png')
