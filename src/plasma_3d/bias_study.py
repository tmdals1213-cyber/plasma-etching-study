"""3D collector-bias transient and one-factor numerical sensitivities. GPL-3.0."""
import argparse,datetime,hashlib,json,os,time,traceback
from pathlib import Path
import numpy as np
import psutil
from pic3d import Grid,Native,OUT,Q,ME,MI,EPS,FREQ,save_json
STUDY=OUT/'bias_study';STUDY.mkdir(exist_ok=True)
CONFIG={
 'control':dict(ny=16,copies=1,per_rf=4000,bias=0),
 'local_bias':dict(ny=16,copies=1,per_rf=4000,bias=-80),
 'fine_grid':dict(ny=32,copies=1,per_rf=4000,bias=-80),
 'more_particles':dict(ny=16,copies=2,per_rf=4000,bias=-80),
 'half_dt':dict(ny=16,copies=1,per_rf=8000,bias=-80)}

def boundary(g):
 y=np.arange(g.ny)*g.dy-g.ly/2;z=np.arange(g.nz)*g.dz-g.lz/2;r=np.hypot(y[:,None],z[None,:])
 # Unit central disc, cosine transition from r=.75 to 1.25 mm, grounded guard.
 return .5*(1+np.cos(np.pi*np.clip((r-.00075)/.0005,0,1)))

def run(name,cycles=6):
 cfg=CONFIG[name];folder=STUDY/name;folder.mkdir(exist_ok=True)
 g=Grid(ny=cfg['ny'],nz=cfg['ny']);source=OUT/'uniform/particles.npz';digest=hashlib.sha256(source.read_bytes()).hexdigest()
 with np.load(source) as a:e=np.tile(a['electrons'],(cfg['copies'],1));i=np.tile(a['ions'],(cfg['copies'],1))
 weight=5600/cfg['copies'];initial=[len(e),len(i)];per_rf=cfg['per_rf'];dt=1/(per_rf*FREQ);steps=cycles*per_rf
 # Change from inherited half-step dt_old to this run's half-step dt, using t0 E.
 ne=g.deposit(e,weight);ni=g.deposit(i,weight);_,*fields=g.solve(Q*(ni-ne),250)
 old_dt=1/(8000*FREQ)
 for p,qm in [(e,-Q/ME),(i,Q/MI)]:
  for axis,field in enumerate(fields):p[:,3+axis]+=.5*(old_dt-dt)*qm*g.gather(p,field)
 shape=boundary(g);patch=g.poisson(np.zeros(g.shape),0.,shape)
 manifest={'case':name,'config':cfg,'grid':g.shape,'domain_m':[g.lx,g.ly,g.lz],'cycles':cycles,'dt_s':dt,'source_sha256':digest,'source':'uniform 3D RF18 saved particles; common initial state, fresh common MCC seed; half-step adjusted for dt',
 'boundary':'Top: 250 cos(wt) V. Bottom: bias*disc(y,z)*ramp(t); y,z periodic; absorbing surfaces.',
 'disc':'r<=0.75 mm: 1; r>=1.25 mm: 0; cosine transition in between, centered at y=z=2 mm',
 'ramp':'sin^2 ramp from zero to full bias over first 0.5 RF cycle','interpretation':'Ideal externally imposed segmented collector potential. Transition regularizes an unresolved segment gap; not a single equipotential Si wafer. No dielectric charging or manufactured gap geometry.',
 'statistics':'Last 3 RF cycles; spatial maps and impact E/angle. Early transient, not equilibrium.',
 'particle_refinement':'Identical particles split into independent MCC histories with half weight; preserves initial charge exactly and does not add independent initial-condition samples.',
 'initial_particles':initial,'weight':weight,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'native_sha256':hashlib.sha256((OUT/'native_particles.dll').read_bytes()).hexdigest(),
 'references':['https://arxiv.org/abs/2103.09642','https://meetings-archive.aps.org/gec/2025/dt4/79/'],
 'limitations':['six-cycle transient; full steady state not established','sensitivity study, not proof of all-axis convergence','fixed neutral Ar; no chemistry/etch/charging','effective excitation channel, not optical radiance','ion flux estimates use finite correlated PIC samples']}
 save_json(folder/'manifest.json',manifest)
 proc=psutil.Process();__import__("resources").configure(16)
 from resources import configure;configure(4 if "check" in __file__ else 16)
 sim=Native(e,i,g,weight,seed=2026120218);del e,i;started=time.perf_counter();frames=[];history=[];all_hits=[];averages=[];average=np.zeros((7,*g.shape));samples=0;cycle_counts=[];last_hits=0;max_residual=0.;max_charge=0.;step=0
 def publish(stage,**extra):
  n,m=sim.counts();save_json(folder/'status.json',{'case':name,'stage':stage,'pid':os.getpid(),'updated':datetime.datetime.now().astimezone().isoformat(),'step':step,'target_steps':steps,'RF_cycles':step/per_rf,'target_RF_cycles':cycles,'electrons':int(n[0]),'ions':int(n[1]),'wall_seconds':time.perf_counter()-started,'memory_MB':proc.memory_info().rss/1e6,'max_poisson_residual':max_residual,'max_charge_error_particles':max_charge,**extra})
 publish('running')
 try:
  for step in range(steps+1):
   ne,ni=sim.deposit();rho=Q*(ni-ne);ramp=np.sin(np.pi/2*min(1,step/(per_rf*.5)))**2
   phi=g.poisson(rho,0.,0.)+250*np.cos(2*np.pi*step/per_rf)*g.unit+cfg['bias']*ramp*patch
   ex=-np.gradient(phi,g.dx,axis=0,edge_order=2);ey=-(np.roll(phi,-1,1)-np.roll(phi,1,1))/(2*g.dy);ez=-(np.roll(phi,-1,2)-np.roll(phi,1,2))/(2*g.dz)
   if step%(per_rf//16)==0:
    n,m=sim.counts();max_residual=max(max_residual,g.residual(phi,rho));max_charge=max(max_charge,float(max(abs((ne*g.volume).sum()/weight-n[0]),abs((ni*g.volume).sum()/weight-n[1]))))
    assert max_residual<1e-9 and max_charge<1e-6
    assert n[0]==initial[0]+n[4]-n[7]-n[8] and n[1]==initial[1]+n[4]-n[9]-n[10]
    omega_dt=float(np.sqrt(ne.max()*Q**2/(ME*EPS))*dt);assert omega_dt<.3 and m[0]<1 and m[1]<.2
    ep,ip=sim.particles();energy=.5*ME*np.sum(ep[:,3:]**2,axis=1)/Q;assert energy.max()<999.999
    rates=sim.mcc.ng*sim.mcc.se[1,np.minimum((energy/.001+.5).astype(int),999999)]*np.linalg.norm(ep[:,3:],axis=1)
    exc=np.zeros(np.prod(g.shape));moments=[np.zeros(np.prod(g.shape)) for _ in range(3)]
    for ids,w in g.weights(ep):exc+=np.bincount(ids,weights=w*rates,minlength=len(exc))
    for ids,w in g.weights(ip):
     for j in range(3):moments[j]+=np.bincount(ids,weights=w*ip[:,3+j],minlength=len(exc))
    exc=exc.reshape(g.shape)*weight/g.volume;denom=ni*g.volume/weight
    velocity=[np.divide(m.reshape(g.shape),denom,out=np.zeros(g.shape),where=denom>0) for m in moments]
    values=np.array([ne,phi,exc,*velocity,ni]);assert np.isfinite(values).all()
    # Snapshot resolution is common across variants; diagnostics retain full mesh averages.
    stride=cfg['ny']//16;frames.append(values[:,::4,::stride,::stride].astype(np.float32))
    if step<steps:average+=values;samples+=1
    hits=sim.hits();all_hits.append(hits)
    history.append([step,step/per_rf,n[0],n[1],omega_dt,*m,max_residual])
    publish('running',omega_pe_dt=omega_dt,max_cell_crossing=float(m[0]),max_collision_probability=float(m[1]))
    if step%per_rf==0 and step:
     # Averages cover samples [cycle_start, cycle_end); boundary sample belongs to next cycle.
     boundary_sample=values if step<steps else 0
     averages.append(((average-boundary_sample)/(samples-(1 if step<steps else 0))).astype(np.float32));average=np.zeros_like(average);samples=0
     if step<steps:average+=values;samples=1
     total=sum(len(h) for h in all_hits);cycle_counts.append(total-last_hits);last_hits=total
     save_json(folder/'cycle_progress.json',{'cycles':step/per_rf,'ion_hits_per_cycle':cycle_counts})
     print(json.dumps({'case':name,'RF':step/per_rf,'seconds':round(time.perf_counter()-started,1)}),flush=True)
    if psutil.virtual_memory().available<8e9:raise RuntimeError('Free memory below 8 GB')
    if time.perf_counter()-started>5400:raise RuntimeError('90-minute bounded study case limit')
   if step==steps:break
   sim.advance(ex,ey,ez,dt,step,stride=10 if per_rf==4000 else 20)
  hits=np.concatenate(all_hits);np.savez_compressed(folder/'fields.npz',fields=np.stack(frames),RF=np.arange(len(frames))/16,channels=['ne','phi','excitation','ion_vx','ion_vy','ion_vz','ni'])
  np.savez_compressed(folder/'cycle_averages.npz',fields=np.stack(averages),channels=['ne','phi','excitation','ion_vx','ion_vy','ion_vz','ni'])
  np.savez_compressed(folder/'hits.npz',hits=hits);ep,ip=sim.particles();np.savez_compressed(folder/'particles.npz',electrons=ep,ions=ip)
  sim.lib.rng_save.argtypes=[__import__('ctypes').c_void_p,__import__('ctypes').c_char_p];sim.lib.rng_save.restype=__import__('ctypes').c_int;assert sim.lib.rng_save(sim.h,str(folder/'rng.txt').encode())==0
  n,m=sim.counts();save_json(folder/'checkpoint.json',{'step':steps,'per_rf':per_rf,'counts':n.tolist(),'metrics':m.tolist(),'weight':weight,'initial_particles':initial,'source_sha256':digest,'particles_sha256':hashlib.sha256((folder/'particles.npz').read_bytes()).hexdigest(),'rng_sha256':hashlib.sha256((folder/'rng.txt').read_bytes()).hexdigest()})
  np.savetxt(folder/'history.csv',history,delimiter=',',header='step,RF,electrons,ions,omega_pe_dt,max_cell_crossing,max_collision_probability,max_energy_eV,poisson_residual',comments='')
  publish('complete',ion_hits=len(hits),particle_balance_exact=True)
 except Exception:publish('failed',error=traceback.format_exc());raise
 finally:sim.close()

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--case',choices=CONFIG,required=True);p.add_argument('--cycles',type=int,default=6);a=p.parse_args();run(a.case,a.cycles)
