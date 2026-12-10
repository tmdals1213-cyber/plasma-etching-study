"""Native phase snapshots + independent frozen-geometry flux. Original runs untouched.
Same reference model, a fresh deterministic-seed run, NOT recovery of old trajectories.
"""
import os
for key in ('OMP_NUM_THREADS','OMP_THREAD_LIMIT'):os.environ[key]='16'
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import json,time,hashlib,shutil,traceback
import numpy as np,psutil
import viennaps as ps,viennals as ls
import runner as original
from io_utils import save_json
BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[1];OUT=BASE/'flux_evolution/native_replay';OUT.mkdir(parents=True,exist_ok=True)
cfg=json.loads((BASE/'configs/reference_025.json').read_text())
from resources import configure
proc=psutil.Process();aff=configure(16)
ps.setDimension(3);ls.setDimension(3);ps.setNumThreads(16);ls.setNumThreads(16);ps.Logger.setLogLevel(ps.LogLevel.ERROR)
start=time.monotonic();status={'stage':'starting','pid':proc.pid,'resources':{'threads':16,'affinity':aff,'priority':'below normal'},'states_completed':0,'states_total':21}
def publish(**kw):
    status.update(kw);status.update(updated=original.now(),wall_seconds=time.monotonic()-start,memory_MB=proc.memory_info().rss/1e6)
    save_json(OUT/'status.json',status)
def guard():
    if (BASE/'STOP_REQUESTED').exists():raise RuntimeError('manual stop requested')
    if psutil.virtual_memory().available<12e9 or proc.memory_info().rss>16e9:raise RuntimeError('memory safeguard')
    if shutil.disk_usage(OUT).free<40e9:raise RuntimeError('disk safeguard')
def ray(seed):
    p=ps.RayTracingParameters();p.raysPerPoint=128;p.useRandomSeeds=False;p.rngSeed=seed;p.maxReflections=1000;p.maxBoundaryHits=1000;p.smoothingNeighbors=1;return p
def model(phase,zero=False):
    m=ps.MultiParticleProcess()
    m.addNeutralParticle(.1 if phase=='deposition' else {ps.Material.Si:.2,ps.Material.Mask:.2,ps.Material.Polymer:.1});m.addIonParticle(1000.)
    if zero:m.setRateFunction(lambda f,mat:0.)
    elif phase=='deposition':m.setRateFunction(lambda f,mat:float(f[1]*.0003125+f[0]*.01))
    else:
        def rate(f,mat):
            a,b={ps.Material.Si:(-.0118125,-.09),ps.Material.Mask:(-.000590625,-.0045),ps.Material.Polymer:(-.00546875,-.003)}.get(mat,(0.,0.));return float(f[1]*a+f[0]*b)
        m.setRateFunction(rate)
    return m
history=json.loads((OUT/'history.json').read_text()) if (OUT/'history.json').exists() else []
g=ps.Domain()
if history:ps.Reader(g,str(OUT/history[-1]['native_file'])).apply()
else:
    g=ps.Domain(gridDelta=.025,xExtent=3.5,yExtent=3.5);ps.MakeHole(domain=g,holeRadius=1.,holeDepth=0.,maskHeight=.6,holeShape=ps.HoleShape.FULL).apply();g.duplicateTopLevelSet(ps.Material.Polymer)

def snapshot(index,phase,cycle):
    guard();tag='initial' if index==0 else f'cycle_{cycle:03d}_{phase}';native=OUT/(tag+'.vpsd')
    publish(stage='saving_native',cycle=cycle,phase=phase,state_index=index)
    ps.Writer(g,str(native)).apply();digest=hashlib.sha256(native.read_bytes()).hexdigest()
    metrics,slices,_=original.summarize(g,cfg);g.saveSurfaceMesh(str(OUT/(tag+'.vtp')),True)
    record={'tag':tag,'cycle':cycle,'phase':phase,'native_file':native.name,'native_sha256':digest,'model_time_s':cycle*16-(11 if phase=='deposition' else 0),'metrics':metrics}
    save_json(OUT/(tag+'_section.json'),dict(record,slices=slices,cfg=cfg,units='um'))
    # Read a separate copy. Diagnostic flux cannot mutate the evolution geometry.
    frozen=ps.Domain();ps.Reader(frozen,str(native)).apply();flux_phase='deposition' if phase=='initial' else phase
    m=model(flux_phase,True);p=ps.Process(frozen,m,0.);p.setFluxEngineType(ps.FluxEngineType.CPU_TRIANGLE);p.setParameters(ray(20261203))
    publish(stage='calculating_flux',flux_phase=flux_phase);wall=time.monotonic();mesh=p.calculateFlux()
    xyz=np.asarray(mesh.getNodes(),float);data=mesh.getCellData();arrays={data.getScalarDataLabel(j):np.asarray(data.getScalarData(j),float) for j in range(data.getScalarDataSize())}
    flux={}
    for field in ('ionFlux','neutralFlux'):
        label=[k for k in arrays if k.startswith(field)];assert len(label)==1
        value=arrays[label[0]];assert value.shape==(len(xyz),) and np.isfinite(value).all() and value.min()>=0;flux[field]=value
    np.savez_compressed(OUT/(tag+'_flux.npz'),xyz_um=xyz,**flux)
    assert hashlib.sha256(native.read_bytes()).hexdigest()==digest
    record.update(flux_phase=flux_phase,flux_seed=20261203,flux_seconds=time.monotonic()-wall,flux_points=len(xyz),flux_fields={k:{'min':float(v.min()),'max':float(v.max())} for k,v in flux.items()})
    history.append(record);save_json(OUT/'history.json',history);publish(stage='state_complete',states_completed=len(history))
    print(json.dumps({'state':index,'tag':tag,'depth_um':metrics['deepest_Si_um'],'flux_s':record['flux_seconds']}),flush=True)

class Progress(ps.AdvectionCallback):
    def __init__(self):super().__init__();self.last=0
    def applyPostAdvect(self,t):
        if time.monotonic()-self.last>3:
            publish(stage='advecting',phase_elapsed_s=float(t));guard();self.last=time.monotonic()
        return True

def run():
    if (OUT/'completion.json').exists():print('Already complete');return
    save_json(OUT/'manifest.json',{'config':cfg,'method':'New native replay of reference settings; phase-end flux recalculated independently on unchanged native snapshots. No surface reconstruction. Original eight cases untouched.','old_replay_equivalence':'Same settings/phase seeds; not bitwise identical to the restarted historical reference. Compare geometry before publication.','normalization':'Native ViennaPS normalized local flux, dimensionless; one fixed range over the full time sequence.','flux_timing':'Phase-end snapshots under that phase source/sticking settings, initial under deposition. Not flux at every advection substep.','resources':status['resources'],'references':['https://github.com/ViennaTools/ViennaPS/blob/v4.7.0/include/viennaps/psDomain.hpp','https://viennatools.github.io/ViennaPS/process/#single-pass-flux-calculation']})
    if not history:snapshot(0,'initial',0)
    for index in range(len(history)-1,20):
        guard();cycle=index//2+1;phase='deposition' if index%2==0 else 'etch';duration=5. if phase=='deposition' else 11.
        publish(stage='advecting',state_index=index+1,cycle=cycle,phase=phase,phase_duration_s=duration,phase_elapsed_s=0.)
        m=model(phase);cb=Progress();m.setAdvectionCallback(cb);p=ps.Process(g,m,duration);p.setFluxEngineType(ps.FluxEngineType.CPU_TRIANGLE);p.setParameters(ray(20261202+index));adv=ps.AdvectionParameters();adv.timeStepRatio=.2;adv.adaptiveTimeStepping=True;p.setParameters(adv)
        p.apply();snapshot(index+1,phase,cycle)
    old=4.448187699252108;depth=history[-1]['metrics']['deepest_Si_um']
    checks={'native_states':len(history),'all_flux_finite_nonnegative':True,'original_depth_um':old,'replay_depth_um':depth,'relative_depth_difference':abs(depth-old)/old,'exact_historical_reproduction_claimed':False,'completed':original.now()}
    assert len(history)==21 and checks['relative_depth_difference']<.05,checks
    save_json(OUT/'completion.json',checks);publish(stage='complete');print(json.dumps(checks),flush=True)
if __name__=='__main__':
    try:run()
    except Exception:publish(stage='failed',error=traceback.format_exc());raise
