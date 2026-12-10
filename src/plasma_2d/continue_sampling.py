"""Resume the 2D transient, collect phase-tagged ion hits, and checkpoint every RF cycle."""
from pathlib import Path
import argparse,datetime,hashlib,json,os,shutil,time
import numpy as np
import psutil
from native import Native
from pic2d import OUT,Q,ME,EPS,FREQ,save_json

RUN=OUT/'continuation';PER_RF=8000;DT=1/(FREQ*PER_RF);WEIGHT=7e4
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def npz_atomic(path,**arrays):
 tmp=path.with_suffix('.tmp')
 with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
 os.replace(tmp,path)
def run(end_rf=16,warmup_rf=4,resume=False):
 RUN.mkdir(exist_ok=True);lock=RUN/'run.lock'
 fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
 sim=None;started=time.perf_counter();last_checkpoint=None
 try:
  try:__import__("resources").configure(4)
  except (psutil.Error,AttributeError):pass
  if resume:
   cp=json.loads((RUN/'checkpoint.json').read_text());assert sha(RUN/'particles.npz')==cp['particles_sha256'] and sha(RUN/'rng.txt')==cp['rng_sha256']
   with np.load(RUN/'particles.npz') as f:e=f['electrons'];i=f['ions']
   first=cp['step'];initial=cp['initial_particles'];sim=Native(e,i);sim.restore(RUN/'rng.txt',cp['counts'][2:],cp['metrics'])
  else:
   assert not (RUN/'status.json').exists(),'Existing continuation: use --resume after reviewing its checkpoint'
   with np.load(OUT/'particles_final.npz') as f:e=f['electrons'];i=f['ions']
   first=2000;initial=[len(e),len(i)];sim=Native(e,i)
  target=round(end_rf*PER_RF);warmup=round(warmup_rf*PER_RF);assert target>first
  g=sim.g;all_hits=[];cycle_hits=[];hist=[];field_sum=np.zeros((5,g.nx,g.ny));field_samples=0
  if resume:
   for path in sorted(RUN.glob('hits_rf_*.npz')):
    with np.load(path) as f:all_hits.append(f['hits'])
  save_json(RUN/'manifest.json',{'model':'2D3V electrostatic PIC-MCC continuation','material_target':'Si','first_step':first,'target_step':target,'steps_per_RF':PER_RF,'dt_s':DT,'statistics_start_step':warmup,'seed':2026120202,'ion_collision_stride':20,'source_particles_sha256':sha(OUT/'particles_final.npz'),'native_source_sha256':sha(OUT/'native_particles.cpp'),'native_binary_sha256':sha(OUT/'native_particles.dll'),'python_source_sha256':sha(Path(__file__)),'initial_particles':initial,'geometry':'25 x 4 mm periodic strip; flat grounded plane','restart_note':'Native backend uses a new documented RNG stream at the 0.25 RF handoff; x,y,half-step velocities and RF phase retained. Further native checkpoints preserve RNG state.','scope':'Transient surface-coupling study; no steady-state or discretization-convergence claim.'})
  max_residual=0.;sample_count=sum(int(np.count_nonzero(a[:,0]>=warmup)) for a in all_hits)
  def publish(stage,step,**extra):
   n,m=sim.counts()
   save_json(RUN/'status.json',{'stage':stage,'pid':os.getpid(),'updated':datetime.datetime.now().astimezone().isoformat(),'step':step,'target_steps':target,'RF_cycles':step/PER_RF,'target_RF_cycles':end_rf,'statistics_start_RF':warmup_rf,'electrons':int(n[0]),'ions':int(n[1]),'grounded_hits_total':int(n[10]),'grounded_hits_sampling':sample_count,'wall_seconds':time.perf_counter()-started,'saved_RF_cycles':last_checkpoint,'max_Poisson_relative_residual':max_residual,**extra})
  publish('sampling' if first>=warmup else 'relaxing',first)
  for step in range(first,target):
   ne,ni=sim.deposit();rho=Q*(ni-ne);phi,ex,ey=g.solve(rho,250*np.cos(2*np.pi*step/PER_RF))
   sim.advance(ex,ey,DT,step,20)
   if step%100==0:field_sum+=np.stack([ne,ni,phi,ex,ey]);field_samples+=1
   if (step+1)%250==0 or step+1==target:
    n,m=sim.counts();hit=sim.hits();cycle_hits.append(hit);sample_count+=int(np.count_nonzero(hit[:,0]>=warmup))
    max_residual=max(max_residual,g.residual(phi,rho))
    assert max_residual<1e-9 and np.isfinite(phi).all()
    assert n[0]==initial[0]+n[4]-n[7]-n[8] and n[1]==initial[1]+n[4]-n[9]-n[10]
    assert m[0]<1 and m[1]<.1,'Particle crossing / collision-probability gate failed'
    assert np.sqrt(ne.max()*Q**2/(ME*EPS))*DT<.2,'Plasma-frequency step screen failed'
    hist.append([step+1,*n.tolist(),*m.tolist()]);publish('sampling' if step+1>=warmup else 'relaxing',step+1)
   if (step+1)%PER_RF==0 or step+1==target:
    cycle=(step+1)//PER_RF;hits=np.concatenate(cycle_hits) if cycle_hits else np.empty((0,7));all_hits.append(hits)
    npz_atomic(RUN/f'hits_rf_{cycle:04d}.npz',hits=hits)
    npz_atomic(RUN/f'fields_rf_{cycle:04d}.npz',mean=field_sum/max(1,field_samples),samples=field_samples,step_end=step+1)
    ee,ii=sim.particles();n,m=sim.counts()
    if (RUN/'particles.npz').exists():shutil.copy2(RUN/'particles.npz',RUN/'previous_particles.npz');shutil.copy2(RUN/'rng.txt',RUN/'previous_rng.txt');shutil.copy2(RUN/'checkpoint.json',RUN/'previous_checkpoint.json')
    npz_atomic(RUN/'particles.npz',electrons=ee,ions=ii);sim.save_rng(RUN/'rng.txt')
    cp={'step':step+1,'initial_particles':initial,'counts':n.tolist(),'metrics':m.tolist(),'particles_sha256':sha(RUN/'particles.npz'),'rng_sha256':sha(RUN/'rng.txt')}
    save_json(RUN/'checkpoint.json',cp);last_checkpoint=(step+1)/PER_RF
    cycle_hits=[];field_sum.fill(0);field_samples=0
    np.savetxt(RUN/'progress.csv',hist,delimiter=',',comments='',header='step,Ne,Ni,e_elastic,e_excitation,e_ionization,i_isotropic,i_back,e_abs_powered,e_abs_grounded,i_abs_powered,i_abs_grounded,max_cross,max_probability,max_energy_eV')
    publish('sampling' if step+1>=warmup else 'relaxing',step+1)
    if (RUN/'STOP_AFTER_RF').exists():publish('stopped_after_checkpoint',step+1);return
    if time.perf_counter()-started>1200:publish('wall_budget_checkpointed',step+1);return
    if psutil.disk_usage(str(RUN)).free<20*1024**3:publish('disk_budget_checkpointed',step+1);return
  hits=np.concatenate(all_hits);npz_atomic(RUN/'all_grounded_hits.npz',hits=hits)
  publish('sampling_complete',target,particle_balance_exact=True)
  print(json.dumps(json.loads((RUN/'status.json').read_text()),indent=2),flush=True)
 except Exception as error:
  save_json(RUN/'failure.json',{'error':repr(error),'updated':datetime.datetime.now().astimezone().isoformat()})
  if sim:
   try:publish('failed',locals().get('step',0),error=str(error))
   except Exception:pass
  raise
 finally:
  if sim:sim.close()
  lock.unlink(missing_ok=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--end-rf',type=int,default=16);p.add_argument('--warmup-rf',type=int,default=4);p.add_argument('--resume',action='store_true');a=p.parse_args();run(a.end_rf,a.warmup_rf,a.resume)
