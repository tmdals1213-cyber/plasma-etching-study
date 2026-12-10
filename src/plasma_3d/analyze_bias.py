"""Descriptive transient statistics; no unsupported confidence or convergence claim."""
import base64,hashlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pic3d import OUT,FREQ,Q,ME,EPS,save_json
from bias_study import CONFIG,STUDY

def stats(h,weight,duration):
 r=np.hypot(h[:,1]-.002,h[:,2]-.002)
 regions={'centre':(r<.00075,np.pi*.00075**2),'edge':((r>=.00075)&(r<.00125),np.pi*(.00125**2-.00075**2)),'guard':(r>=.00125,.004**2-np.pi*.00125**2)}
 result={}
 for name,(sel,area) in regions.items():
  a=h[sel];rr=r[sel];radial=(a[:,6]*(a[:,1]-.002)+a[:,7]*(a[:,2]-.002))/np.maximum(rr,1e-30)
  result[name]={'hits':len(a),'flux_m2s':len(a)*weight/(duration*area),'mean_energy_eV':float(a[:,3].mean()) if len(a) else None,'mean_angle_deg':float(a[:,4].mean()) if len(a) else None,'mean_radial_angle_deg':float(np.degrees(np.arctan2(radial,a[:,5])).mean()) if len(a) else None}
 return result

reports={};volumes={};meanvolumes={};histograms={};paths={}
for name,cfg in CONFIG.items():
 folder=STUDY/name;status=json.loads((folder/'status.json').read_text());assert status['stage']=='complete',name
 manifest=json.loads((folder/'manifest.json').read_text());cycles=manifest['cycles'];per=cfg['per_rf'];weight=manifest['weight']
 with np.load(folder/'hits.npz') as f:h=f['hits']
 sample=h[(h[:,0]>=(cycles-3)*per)&(h[:,0]<cycles*per)];regional=stats(sample,weight,3/FREQ)
 blocks=[stats(h[(h[:,0]>=cycle*per)&(h[:,0]<(cycle+1)*per)],weight,1/FREQ) for cycle in range(cycles-3,cycles)]
 earlier=[stats(h[(h[:,0]>=cycle*per)&(h[:,0]<(cycle+1)*per)],weight,1/FREQ) for cycle in range(cycles)]
 count,_,_=np.histogram2d(sample[:,1],sample[:,2],bins=8,range=[[0,.004],[0,.004]])
 energy,_,_=np.histogram2d(sample[:,1],sample[:,2],bins=8,range=[[0,.004],[0,.004]],weights=sample[:,3])
 energy=np.divide(energy,count,out=np.full_like(count,np.nan),where=count>0)
 centre=sample[np.hypot(sample[:,1]-.002,sample[:,2]-.002)<.00075]
 hist,_=np.histogram(centre[:,3],bins=np.arange(0,251,5));histograms[name]=hist;assert hist.sum()==len(centre), 'Energy histogram must include every central hit'
 means=[b['centre']['mean_energy_eV'] for b in blocks];fluxes=[b['centre']['flux_m2s'] for b in blocks]
 with np.load(folder/'particles.npz') as p:electrons=p['electrons']
 bulk=electrons[(electrons[:,0]>=.005)&(electrons[:,0]<=.020)];thermal=bulk[:,3:]-bulk[:,3:].mean(axis=0);te=float(ME*np.mean(np.sum(thermal**2,axis=1))/(3*Q));nb=len(bulk)*weight/(.015*.004*.004);ld=float(np.sqrt(EPS*te/(nb*Q)))
 resolution={'bulk_temperature_equivalent_eV':te,'bulk_density_m3':nb,'bulk_Debye_length_um':ld*1e6,'dx_over_bulk_Debye':.000125/ld,'dy_over_bulk_Debye':(.004/cfg['ny'])/ld,'note':'Representative bulk second-moment estimate, not a local Debye-resolution guarantee for a non-Maxwellian discharge.'}
 reports[name]={'status':status,'config':cfg,'sample_RF':[cycles-3,cycles],'regions':regional,'per_cycle_regions':earlier,'centre_late_cycle_energy_range_eV':[min(means),max(means)],'centre_late_cycle_flux_relative_range':float((max(fluxes)-min(fluxes))/np.mean(fluxes)),'impact_map_count':count.astype(int).tolist(),'impact_map_mean_energy_eV':[[None if np.isnan(v) else float(v) for v in row] for row in energy],'min_hits_per_map_bin':int(count.min()),'particle_balance_exact':status['particle_balance_exact'],'resolution_screen':resolution}
 with np.load(folder/'fields.npz') as f:volumes[name]=f['fields'];rf=f['RF']
 with np.load(folder/'cycle_averages.npz') as f:meanvolumes[name]=f['fields'][:,:,::4,::(cfg['ny']//16),::(cfg['ny']//16)]
 paths[name]=hashlib.sha256((folder/'fields.npz').read_bytes()).hexdigest()

base=reports['local_bias']['regions']['centre'];sensitivity={}
for name in ['fine_grid','more_particles','half_dt']:
 r=reports[name]['regions']['centre'];sensitivity[name]={'centre_energy_difference_eV':r['mean_energy_eV']-base['mean_energy_eV'],'centre_flux_relative_difference':r['flux_m2s']/base['flux_m2s']-1,'centre_angle_difference_deg':r['mean_angle_deg']-base['mean_angle_deg']}
control=reports['control']['regions']['centre'];energy_delta=base['mean_energy_eV']-control['mean_energy_eV'];flux_ratio=base['flux_m2s']/control['flux_m2s'];max_energy_sens=max(abs(v['centre_energy_difference_eV']) for v in sensitivity.values());max_flux_sens=max(abs(v['centre_flux_relative_difference']) for v in sensitivity.values())
energy_consistent=all(reports[n]['regions']['centre']['mean_energy_eV']>control['mean_energy_eV'] for n in CONFIG if n!='control')
summary=f"6-RF transient; statistics from RF +3 to +6. Central incident energy: grounded control {control['mean_energy_eV']:.1f} eV → local −80 V bias {base['mean_energy_eV']:.1f} eV. Central ion flux ratio: {flux_ratio:.2f}. Across mesh/particle/timestep variations, central mean energy changes by up to {max_energy_sens:.1f} eV and flux by {max_flux_sens*100:.0f}%. Energy increase {'persists in all variants' if energy_consistent else 'is not consistent across variants'}. No steady-state, experimental, or etch validation. Coarse lateral cells exceed the representative bulk Debye length; the fine mesh improves this. Flux and detailed shapes require more statistics."
report={'summary':summary,'cases':reports,'sensitivity':sensitivity,'central_energy_increase_eV':energy_delta,'central_flux_ratio':flux_ratio,'energy_increase_all_variants':energy_consistent,'validation_scope':'One-factor transient sensitivities, not proof of convergence. Fine-grid case keeps particle count fixed, increasing cell noise. Particle splitting keeps the same initial empirical distribution. No independent-seed ensemble. Three RF blocks are correlated and nonstationary; their spread is descriptive, not a confidence interval.','physical_scope':'Externally imposed smooth biased-disc collector boundary; grounded periodic guard. No resolved dielectric gaps, self-consistent circuit, secondary emission, gas flow or surface chemistry.','source_hashes':paths,'references':['https://arxiv.org/abs/2103.09642','https://meetings-archive.aps.org/gec/2025/dt4/79/']}
save_json(STUDY/'report.json',report)

plt.style.use('dark_background');fig,axes=plt.subplots(2,3,figsize=(15,8.5),layout='constrained');fig.patch.set_facecolor('#080e1d')
for ax in axes.flat:ax.set_facecolor('#101b2b')
vmax=max(max(v for row in reports[n]['impact_map_mean_energy_eV'] for v in row if v is not None) for n in ['control','local_bias'])
for ax,name in zip(axes[0,:2],['control','local_bias']):
 z=np.array(reports[name]['impact_map_mean_energy_eV'],dtype=float).T;im=ax.imshow(z,origin='lower',extent=[0,4,0,4],cmap='magma',vmin=0,vmax=vmax);ax.set(title=name.replace('_',' '),xlabel='y [mm]',ylabel='z [mm]');ax.add_patch(plt.Circle((2,2),.75,fill=False,color='cyan',ls='--'))
fig.colorbar(im,ax=axes[0,:2],label='Mean impact energy [eV]',shrink=.85)
for name,color in [('control','#7fc8f8'),('local_bias','#ed87db')]:
 h=histograms[name];axes[0,2].stairs(h/max(1,h.sum()),np.arange(0,251,5),label=name,color=color)
axes[0,2].set(title='Centre: incident energy distribution',xlabel='Energy [eV]',ylabel='Fraction / 5 eV');axes[0,2].legend()
for name in CONFIG:
 means=[r['centre']['mean_energy_eV'] for r in reports[name]['per_cycle_regions']];axes[1,0].plot(np.arange(1,len(means)+1),means,marker='.',label=name)
axes[1,0].set(title='Early-time response',xlabel='RF cycles after bias switch',ylabel='Centre mean energy [eV]');axes[1,0].legend(fontsize=8)
labels=['control','bias','fine mesh','2× particles','half dt'];values=[reports[n]['regions']['centre']['mean_energy_eV'] for n in CONFIG];axes[1,1].bar(labels,values,color=['#7fc8f8']+['#bc77d7']*4);axes[1,1].set(title='Numerical sensitivity',ylabel='Centre mean impact energy [eV]');axes[1,1].tick_params(axis='x',rotation=25)
axes[1,2].axis('off');axes[1,2].text(0,.98,'Ar 10 Pa · 13.56 MHz\n25 × 4 × 4 mm periodic domain\n6 RF cycles · late 3 RF sampled\n\nDisc: −80 V, grounded guard\nCentral plateau radius: 0.75 mm\nCosine edge to radius: 1.25 mm\n\nTransient sensitivity study\nNot equilibrium or etch validation\nFlux: finite, correlated samples',va='top',fontsize=11)
fig.suptitle('3D local collector bias: where ions land, and with what energy',fontsize=16);fig.savefig(STUDY/'comparison.png',dpi=150);plt.close(fig)

channels={'ne':(0,'Electron number density nₑ','m⁻³'),'phi':(1,'Electric potential φ','V'),'excitation':(2,'Electron-impact excitation rate Rₑₓc','m⁻³ s⁻¹'),'ion_vx':(3,'Mean ion velocity x','m s⁻¹'),'ion_vy':(4,'Mean ion velocity y','m s⁻¹'),'ion_vz':(5,'Mean ion velocity z','m s⁻¹')}
scales={}
for key,(ch,title,unit) in channels.items():scales[key]={'min':min(0,min(float(a[:,ch].min()) for a in volumes.values())),'max':max(float(a[:,ch].max()) for a in volumes.values()),'title':title,'unit':unit}
def encode_series(series):
 frames=[]
 for f in series:
  record={}
  for key,(ch,*_) in channels.items():
   s=scales[key];v=f[ch];v=np.concatenate([v,v[:,:1,:]],axis=1);v=np.concatenate([v,v[:,:,:1]],axis=2);quant=np.rint((v-s['min'])/max(1e-30,s['max']-s['min'])*65535).clip(0,65535).astype('<u2');record[key]=base64.b64encode(quant.tobytes()).decode('ascii')
  frames.append(record)
 return frames
cases={name:{'frames':encode_series(a),'averages':encode_series(meanvolumes[name]),'native_grid':[201,CONFIG[name]['ny'],CONFIG[name]['ny']],'collector_bias_V':CONFIG[name]['bias']} for name,a in volumes.items()}
# All vector fields use the same snapshot clock as scalar fields.
(STUDY/'view.tmp').write_text(json.dumps({'shape':[51,17,17],'sourceRF':18,'rf':rf.tolist(),'scales':scales,'cases':cases,'summary':summary},separators=(',',':')),encoding='utf-8')
(STUDY/'view.tmp').replace(STUDY/'view.json')
print(json.dumps({'summary':summary,'view_MB':(STUDY/'view.json').stat().st_size/1e6}))
