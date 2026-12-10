"""3D Bosch feature evolution, adapted from ViennaPS v4.7.0 Bosch ray tracing.
GPL-3.0; upstream source hashes and license are in ./upstream.
Prescribed species fluxes/effective material rates, NOT a mixed-gas plasma solve.
"""
from pathlib import Path
import os,sys,json
_threads=16
if '--config' in sys.argv:
 _threads=json.loads(Path(sys.argv[sys.argv.index('--config')+1]).read_text(encoding='utf-8')).get('threads',16)
_threads=max(1,min(16,_threads))
os.environ['OMP_NUM_THREADS']=str(_threads);os.environ['OMP_THREAD_LIMIT']=str(_threads)
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import argparse,json,time,datetime,hashlib,sys,traceback,shutil,importlib.metadata
import numpy as np
import psutil
import viennaps as ps
import viennals as ls
from io_utils import save_json
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]

def save(path,obj):
 return save_json(path,obj,best_effort=Path(path).name in ('status.json','active.json'))

def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).isoformat()

def material_mesh(geometry,material):
 mesh=ls.Mesh();ls.ToSurfaceMesh(geometry.getMaterialLevelSet(material),mesh).apply()
 return np.asarray(mesh.getNodes(),dtype=float),np.asarray(mesh.getTriangles(),dtype=int)

def slice_segments(nodes,triangles,plane=0.):
 out=[]
 if len(triangles)==0:return out
 pts=nodes[triangles];yv=pts[:,:,1]-plane
 for tri in pts[(yv.min(axis=1)<=0)&(yv.max(axis=1)>=0)]:
  hits=[]
  for a,b in [(0,1),(1,2),(2,0)]:
   va,vb=tri[a,1]-plane,tri[b,1]-plane
   if va*vb<0: p=tri[a]+va/(va-vb)*(tri[b]-tri[a]);hits.append([float(p[0]),float(p[2])])
   elif abs(va)<1e-12:hits.append([float(tri[a,0]),float(tri[a,2])])
  if len(hits)>=2 and np.linalg.norm(np.array(hits[0])-hits[1])>1e-10:out.append(hits[:2])
 return out

def summarize(geometry,cfg):
 result={};slices={};meshes={}
 for label,mat in [('Si',ps.Material.Si),('Mask',ps.Material.Mask),('Polymer',ps.Material.Polymer)]:
  nodes,tris=material_mesh(geometry,mat)
  if not len(nodes):result[label]={'nodes':0};slices[label]=[];continue
  assert np.isfinite(nodes).all();slices[label]=slice_segments(nodes,tris)
  result[label]={'nodes':len(nodes),'triangles':len(tris),'min_z_um':float(nodes[:,2].min()),'max_z_um':float(nodes[:,2].max())}
  meshes[label]=(nodes,tris)
  if label=='Si':
   r=np.hypot(nodes[:,0],nodes[:,1]);central=nodes[r<max(cfg['dx_um']*2,cfg['radius_um']*.15),2]
   result['deepest_Si_um']=float(max(0,-nodes[:,2].min()));result['centre_Si_depth_um']=float(max(0,-np.median(central))) if len(central) else None
   result['aspect_ratio_depth_over_diameter']=result['deepest_Si_um']/(2*cfg['radius_um'])
   # Ring-wise radial envelope for shape/scallop analysis. No roughness claim
   # below several grid cells; preserve min/max and sample count.
   profile=[];d=result['deepest_Si_um'];dz=max(cfg['dx_um']*2,.05)
   for depth in np.arange(dz,max(d-dz,dz),dz):
    select=(abs(nodes[:,2]+depth)<dz/2)&(r>cfg['radius_um']*.3)
    if select.sum()>5:profile.append([float(depth),float(np.median(r[select])),float(np.quantile(r[select],.1)),float(np.quantile(r[select],.9)),int(select.sum())])
   result['radius_profile_um']=profile
 return result,slices,meshes

def run(config_path,resume=False):
 cfg=json.loads(Path(config_path).read_text(encoding='utf-8'));folder=OUT/'runs'/cfg['name'];folder.mkdir(parents=True,exist_ok=True)
 ps.setDimension(3);ls.setDimension(3);ps.setNumThreads(min(16,cfg.get('threads',16)));ls.setNumThreads(min(16,cfg.get('threads',16)));ps.Logger.setLogLevel(ps.LogLevel.ERROR)
 proc=psutil.Process();__import__("resources").configure(16)
 from resources import configure;affinity=configure(cfg.get("threads",16))
 started=time.monotonic();time_limited=cfg.get('wall_time_limit_enabled',False)
 deadline=started+cfg.get('wall_hours',42)*3600 if time_limited else float('inf');checkpoint_path=folder/'checkpoint.json'
 history=[];index=0;phase_offset=0.;geometry=ps.Domain();slot=0
 if resume and checkpoint_path.exists():
  cp=json.loads(checkpoint_path.read_text(encoding='utf-8'));assert cp['config_sha256']==hashlib.sha256(Path(config_path).read_bytes()).hexdigest()
  ps.Reader(geometry,str(folder/cp['domain_file'])).apply();index=cp['phase_index'];phase_offset=cp['phase_elapsed_s'];slot=cp['slot']
  if (folder/'history.json').exists():history=json.loads((folder/'history.json').read_text(encoding='utf-8'))
 else:
  if checkpoint_path.exists():raise RuntimeError('Existing run; use --resume or a new name')
  geometry=ps.Domain(gridDelta=cfg['dx_um'],xExtent=cfg.get('extent_um',3.5),yExtent=cfg.get('extent_um',3.5))
  ps.MakeHole(domain=geometry,holeRadius=cfg['radius_um'],holeDepth=0.,maskHeight=cfg['mask_um'],holeShape=ps.HoleShape.FULL).apply()
  geometry.duplicateTopLevelSet(ps.Material.Polymer)
 phases=[(cycle,phase,cfg['dep_s'] if phase=='deposition' else cfg['etch_s']) for cycle in range(1,cfg['cycles']+1) for phase in ['deposition','etch']]
 cfg_hash=hashlib.sha256(Path(config_path).read_bytes()).hexdigest();status={'name':cfg['name'],'stage':'initializing','pid':proc.pid,'started':now(),'cfg':cfg,'resources':{'affinity':affinity,'threads':cfg.get('threads',16),'priority':'below normal','engine':'CPU_TRIANGLE','memory_floor_GB':12,'disk_floor_GB':40,'rss_limit_GB':16}}
 save(folder/'manifest.json',{'config':cfg,'config_sha256':cfg_hash,'ViennaPS':importlib.metadata.version('ViennaPS'),'ViennaLS':importlib.metadata.version('ViennaLS'),'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'upstream':'ViennaPS v4.7.0 examples/boschProcess/boschProcessRayTracing.py','license':'GPL-3.0','physics':'3D multi-material level-set advection and Monte Carlo species fluxes. Effective rates from upstream Ertl/Selberherr reproduction; no new Ar PIC or SF6/C4F8 plasma simulation.','boundaries':'Reflective lateral cell boundaries; full circular hole, not a 2D extrusion or imposed axial symmetry.','time':'Nominal model seconds; coefficients not calibrated to this user\'s equipment.','restart':'Phase/subphase geometry checkpoint; random seed retained by phase, but MC stream is not bitwise resumed.'})
 def publish(**kw):
  status.update(kw);status.update(updated=now(),wall_time_limit_enabled=time_limited,wall_seconds=time.monotonic()-started,memory_MB=proc.memory_info().rss/1e6,available_RAM_GB=psutil.virtual_memory().available/1e9)
  save(folder/'status.json',status);save(OUT/'active.json',status)
 def checkpoint(idx,elapsed):
  nonlocal slot
  slot=1-slot;file=f'checkpoint_{slot}.vpsd';ps.Writer(geometry,str(folder/file)).apply();assert (folder/file).stat().st_size>0
  save(checkpoint_path,{'phase_index':idx,'phase_elapsed_s':elapsed,'domain_file':file,'slot':slot,'config_sha256':cfg_hash,'updated':now()})
 def snapshot(tag,cycle,phase,model_seconds):
  metrics,slices,meshes=summarize(geometry,cfg);file=f'{tag}.vtp';geometry.saveSurfaceMesh(str(folder/file),True)
  record={'tag':tag,'cycle':cycle,'phase':phase,'model_time_s':model_seconds,'wall_seconds':time.monotonic()-started,'metrics':metrics,'surface_file':file}
  history.append(record);save(folder/'history.json',history)
  preview={'name':cfg['name'],'cycle':cycle,'phase':phase,'model_time_s':model_seconds,'cfg':cfg,'metrics':metrics,'slices':slices,'units':'um','section':'y=0 cut through actual computed 3D volume','updated':now()}
  save(folder/'preview.json',preview);save(folder/(tag+'_section.json'),preview);save(OUT/'preview.json',preview)
  # Compact real 3D triangle data for a cutaway viewer. Surface uncertainty is
  # set by the level-set grid, not the visualization triangle count.
  if phase=='etch' or cycle==0:
   meshout={}
   for label,(nodes,tris) in meshes.items():
    if label=='Polymer':continue
    take=tris[np.mean(nodes[tris,1],axis=1)<=0]
    take=take[::max(1,int(np.ceil(len(take)/18000)))]
    meshout[label]=np.round(nodes[take],5).tolist()
   cutaway={'name':cfg['name'],'cycle':cycle,'phase':phase,'meshes':meshout,'units':'um','display':'y<=0 cutaway; Si and mask surfaces; polymer in section view; triangles subsampled for display only'}
   save(folder/'cutaway.json',cutaway);save(OUT/'cutaway.json',cutaway)
  publish(metrics=metrics,preview=f'/bosch-preview.json',saved_phase=phase)
  return record
 # Upstream effective rates, conversion Angstrom^3/atom * atoms/cm2/s * 1e-20.
 dep_model=ps.MultiParticleProcess();dep_model.addNeutralParticle(.1);dep_model.addIonParticle(cfg.get('ion_exponent',1000.))
 etch_model=ps.MultiParticleProcess();etch_model.addNeutralParticle({ps.Material.Si:.2,ps.Material.Mask:.2,ps.Material.Polymer:.1});etch_model.addIonParticle(cfg.get('ion_exponent',1000.))
 def dep_rate(flux,material):return float(flux[1]*.0003125+flux[0]*.01)
 def etch_rate(flux,material):
  ion,neutral={ps.Material.Si:(-.0118125,-.09),ps.Material.Mask:(-.000590625,-.0045),ps.Material.Polymer:(-.00546875,-.003)}.get(material,(0.,0.))
  return float(flux[1]*ion+flux[0]*neutral)
 dep_model.setRateFunction(dep_rate);etch_model.setRateFunction(etch_rate)
 # Note: alphaPoly=-125 A^3/atom and Flux_ionE=4.375e15 -> -0.00546875 um/s.
 ray=ps.RayTracingParameters();ray.raysPerPoint=cfg['rays'];ray.useRandomSeeds=False;ray.rngSeed=cfg.get('seed',20261202);ray.maxReflections=1000;ray.maxBoundaryHits=1000;ray.smoothingNeighbors=1
 adv=ps.AdvectionParameters();adv.timeStepRatio=cfg.get('cfl',.2);adv.adaptiveTimeStepping=True
 # First-order spatial / forward Euler, matching conservative upstream defaults;
 # mesh and CFL comparisons are explicitly scheduled rather than assuming accuracy.
 processes={}
 class Progress(ps.AdvectionCallback):
  def __init__(self):super().__init__();self.last=0.;self.last_checkpoint=time.monotonic();self.elapsed=0.;self.reason=None
  def applyPostAdvect(self,t):
   self.elapsed=float(t);wall=time.monotonic()
   if wall-self.last>2:
    publish(stage='running',phase_index=index,cycle=phases[index][0],phase=phases[index][1],phase_elapsed_s=phase_offset+self.elapsed,phase_duration_s=phases[index][2],phase_fraction=min(1,(phase_offset+self.elapsed)/phases[index][2]),completed_phases=index,total_phases=len(phases));self.last=wall
   if wall-self.last_checkpoint>300:checkpoint(index,phase_offset+self.elapsed);self.last_checkpoint=wall
   if wall>deadline:self.reason='wall_budget_reached'
   elif (OUT/'STOP_REQUESTED').exists():self.reason='stop_requested'
   elif psutil.virtual_memory().available<12e9:self.reason='memory_floor'
   elif proc.memory_info().rss>16e9:self.reason='worker_memory_limit'
   elif shutil.disk_usage(folder).free<40e9:self.reason='disk_floor'
   return self.reason is None
 callback=Progress();dep_model.setAdvectionCallback(callback);etch_model.setAdvectionCallback(callback)
 for phase,model in [('deposition',dep_model),('etch',etch_model)]:
  process=ps.Process(geometry,model,1.);process.setFluxEngineType(ps.FluxEngineType.CPU_TRIANGLE);process.setParameters(ray);process.setParameters(adv);processes[phase]=process
 try:
  publish(stage='running',completed_phases=index,total_phases=len(phases));
  if not history:snapshot('initial',0,'initial',0.);checkpoint(0,0.)
  while index<len(phases):
   cycle,phase,duration=phases[index];remaining=duration-phase_offset
   if remaining>1e-8:
    ray.rngSeed=cfg.get('seed',20261202)+index;process=processes[phase];process.setParameters(ray);process.setProcessDuration(remaining);callback.elapsed=0.;callback.reason=None
    publish(phase_index=index,cycle=cycle,phase=phase,phase_elapsed_s=phase_offset,phase_duration_s=duration,phase_fraction=phase_offset/duration)
    phase_started=time.monotonic();process.apply();elapsed=phase_offset+callback.elapsed
    if callback.reason:
     checkpoint(index,min(duration,elapsed));publish(stage='checkpointed_stop',reason=callback.reason);return
    assert elapsed>=duration-1e-6,(elapsed,duration)
    model_time=sum(t for _,_,t in phases[:index+1]);snapshot(f'cycle_{cycle:03d}_{phase}',cycle,phase,model_time)
    print(json.dumps({'case':cfg['name'],'cycle':cycle,'phase':phase,'phase_wall_s':time.monotonic()-phase_started,'depth_um':history[-1]['metrics'].get('deepest_Si_um')}),flush=True)
   index+=1;phase_offset=0.;checkpoint(index,0.)
  publish(stage='complete',completed_phases=index,total_phases=len(phases));save(folder/'completion.json',{'completed':now(),'wall_seconds':time.monotonic()-started,'metrics':history[-1]['metrics'],'cycles':cfg['cycles']})
 except Exception:publish(stage='failed',error=traceback.format_exc());raise

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();run(a.config,a.resume)
