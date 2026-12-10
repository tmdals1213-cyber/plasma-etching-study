"""Bounded matched 3D transient cases; no steady-state or etch claim."""
import argparse,datetime,hashlib,json,os,time,traceback
import numpy as np
import psutil
from pic3d import Grid,Native,OUT,Q,ME,EPS,FREQ,save_json

def run(case,steps):
 folder=OUT/case;folder.mkdir(exist_ok=True);g=Grid();rng=np.random.default_rng(42603)
 source=OUT.parent/'plasma_2d/continuation/particles.npz';cp=json.loads(source.with_name('checkpoint.json').read_text())
 digest=hashlib.sha256(source.read_bytes()).hexdigest();assert digest==cp['particles_sha256']
 def lift(a):
  # Two independently positioned z replicas; preserve source x,y and 3 velocities.
  b=np.tile(a,(2,1));return np.column_stack([b[:,:2],rng.uniform(0,g.lz,len(b)),b[:,2:]])
 with np.load(source) as a:e=lift(a['electrons']);i=lift(a['ions'])
 initial=[len(e),len(i)];weight=7e4*(g.ly*g.lz/1e-4)/2;dt=1/(8000*FREQ)
 manifest={'model':'3D3V electrostatic Ar PIC-MCC','case':case,'grid':g.shape,'domain_m':[g.lx,g.ly,g.lz],
  'pressure_Pa':10,'gas_K':350,'RF_Hz':FREQ,'dt_s':dt,'steps':steps,'initial_particles':initial,'weight':weight,
  'source_sha256':digest,'source_RF':16,'source_note':'2D RF16 checkpoint lifted into z with 2 random-position replicas; inherited leapfrog velocities; not an exact 3D restart.',
  'boundary':'x=0: 250 cos(wt) [1+a(t) cos(2pi y/Ly) cos(2pi z/Lz)] V; x=L: ground; periodic y,z; absorbing electrodes',
  'modulation':0 if case=='uniform' else .15,'ramp':'a reaches target smoothly over first 0.5 RF cycle',
  'interpretation':'Prescribed patterned boundary potential, representing an idealized independently driven electrode array. Not a single equipotential metal electrode or a modeled manufactured apparatus.',
  'limitations':['2 RF transient, not equilibrium','mesh/time/particle convergence pending','no reactor gas flow or mixed-gas chemistry','no 3D surface evolution or plasma-surface feedback','excitation rate is an effective-channel proxy, not optical intensity'],
  'solver_sha256':hashlib.sha256((OUT/'pic3d.py').read_bytes()).hexdigest(),'native_sha256':hashlib.sha256((OUT/'native_particles.cpp').read_bytes()).hexdigest()}
 save_json(folder/'manifest.json',manifest)
 try:
  proc=psutil.Process();__import__("resources").configure(16)
 except psutil.Error:pass
 sim=Native(e,i,g,weight);del e,i;start=time.perf_counter();frames=[];history=[];max_residual=0.;max_charge=0.
 def status(stage,step,**extra):
  n,m=sim.counts();save_json(folder/'status.json',{'case':case,'stage':stage,'pid':os.getpid(),'updated':datetime.datetime.now().astimezone().isoformat(),'step':step,'target_steps':steps,'RF_cycles':step/8000,'target_RF_cycles':steps/8000,'electrons':int(n[0]),'ions':int(n[1]),'wall_seconds':time.perf_counter()-start,'max_poisson_residual':max_residual,'max_charge_error_particles':max_charge,**extra})
 step=0;status('running',step)
 try:
  for step in range(steps+1):
   ne,ni=sim.deposit();rho=Q*(ni-ne);amp=(0 if case=='uniform' else .15)*np.sin(.5*np.pi*min(1,step/4000))**2
   phi,ex,ey,ez=g.solve(rho,250*np.cos(2*np.pi*step/8000),amp)
   if step%200==0 or step==steps:
    n,m=sim.counts();res=g.residual(phi,rho);max_residual=max(max_residual,res)
    charge=max(abs((ne*g.volume).sum()/weight-n[0]),abs((ni*g.volume).sum()/weight-n[1]));max_charge=max(max_charge,float(charge))
    assert res<1e-9 and charge<1e-6
    assert n[0]==initial[0]+n[4]-n[7]-n[8] and n[1]==initial[1]+n[4]-n[9]-n[10]
    assert all(np.isfinite(v).all() for v in [ne,ni,phi,ex,ey,ez])
    omega_dt=float(np.sqrt(ne.max()*Q**2/(ME*EPS))*dt);assert omega_dt<.3 and m[0]<1 and m[1]<.2
    ep,_=sim.particles();energy=.5*ME*np.sum(ep[:,3:]**2,axis=1)/Q;assert energy.max()<999.999
    ix=np.minimum((energy/.001+.5).astype(int),999999);rates=sim.mcc.ng*sim.mcc.se[1,ix]*np.linalg.norm(ep[:,3:],axis=1)
    exc=np.zeros(np.prod(g.shape))
    for ids,w in g.weights(ep):exc+=np.bincount(ids,weights=w*rates,minlength=len(exc))
    exc=exc.reshape(g.shape)*weight/g.volume
    frames.append(np.array([ne[::4],ni[::4],phi[::4],ex[::4],ey[::4],ez[::4],exc[::4]],dtype=np.float32))
    history.append([step,step*dt,n[0],n[1],res,omega_dt,*m,*n[2:]])
    status('running',step,omega_pe_dt=omega_dt,max_cell_crossing=float(m[0]),max_collision_probability=float(m[1]))
    if step%2000==0:print(json.dumps({'case':case,'RF':step/8000,'seconds':round(time.perf_counter()-start,1)}),flush=True)
    if psutil.virtual_memory().available<8e9:raise RuntimeError('Free memory below 8 GB; stopping this bounded pilot')
    if time.perf_counter()-start>2400:raise RuntimeError('40 minute case budget exceeded')
   if step==steps:break
   sim.advance(ex,ey,ez,dt,step)
  fields=np.stack(frames);np.savez_compressed(folder/'fields.npz',fields=fields,RF=np.array([h[0]/8000 for h in history]),channels=['ne','ni','phi','ex','ey','ez','excitation'])
  ep,ip=sim.particles();np.savez_compressed(folder/'particles.npz',electrons=ep,ions=ip);hits=sim.hits();np.savez_compressed(folder/'grounded_hits.npz',hits=hits)
  np.savetxt(folder/'history.csv',history,delimiter=',',header='step,time_s,electrons,ions,poisson_residual,omega_pe_dt,max_cell_crossing,max_collision_probability,max_energy_eV,e_elastic,e_excitation,ionization,i_isotropic,i_backscatter,e_top,e_ground,i_top,i_ground',comments='')
  report={'case':case,'RF_cycles':steps/8000,'physical_time_ns':steps*dt*1e9,'wall_seconds':time.perf_counter()-start,'frames':len(frames),'initial_particles':initial,'final_particles':[len(ep),len(ip)],'grounded_hits':len(hits),'mean_grounded_energy_eV':float(hits[:,3].mean()) if len(hits) else None,'max_poisson_residual':max_residual,'max_charge_error_particles':max_charge,'particle_balance_exact':True,'max_transverse_E_Vm':float(np.hypot(fields[:,4],fields[:,5]).max()),'scope':'Transient implementation demonstration; not steady-state, convergence-validated, or a 3D etch calculation.'}
  save_json(folder/'report.json',report);status('complete',step);print(json.dumps(report),flush=True)
 except Exception:
  status('failed',step,error=traceback.format_exc());raise
 finally:sim.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--case',choices=['uniform','patterned'],required=True);p.add_argument('--steps',type=int,default=16000);a=p.parse_args();run(a.case,a.steps)
