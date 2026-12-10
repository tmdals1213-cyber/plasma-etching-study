"""Model-based 3D source samples traced to first surface contact on saved meshes.

These are new MC samples, not recorded histories of the advancing solver.
Surface reflection is deliberately outside these displayed incident segments.
"""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,time,hashlib,argparse
import psutil
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
from resources import configure
p=psutil.Process();configure(1)
import numpy as np
import vtk
vtk.vtkSMPTools.SetBackend('Sequential')
parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,default=OUT/'runs/reference_025');parser.add_argument('--target',type=Path,default=OUT/'incident_paths');args=parser.parse_args()
run=args.run;target=args.target;target.mkdir(parents=True,exist_ok=True)
history=json.loads((run/'history.json').read_text(encoding='utf-8'));rng=np.random.default_rng(20261204)
# Reuse samples across geometries: variation in intersections comes from geometry.
sources=[]
for species,N,power in [('ion',4096,1000),('neutral',2048,1)]:
    origins=rng.uniform(-1.75,1.75,(N,2));mu=rng.random(N)**(1/(power+1));phi=rng.uniform(0,2*np.pi,N)
    dirs=np.column_stack((np.sqrt(1-mu**2)*np.cos(phi),np.sqrt(1-mu**2)*np.sin(phi),-mu))
    for origin,direction in zip(origins,dirs):sources.append((species,origin,direction))
assert abs(np.mean([-v[2] for s,o,v in sources if s=='ion'])-1001/1002)<.0001
records=[];start=time.monotonic()
for idx,h in enumerate(history):
    file=run/h.get('surface_file',h['tag']+'.vtp');reader=vtk.vtkXMLPolyDataReader();reader.SetFileName(str(file));reader.Update();mesh=reader.GetOutput()
    locator=vtk.vtkStaticCellLocator();locator.SetDataSet(mesh);locator.BuildLocator()
    cell=vtk.vtkGenericCell();saved=[];hit_count={'ion':0,'neutral':0};miss=0;boundaries=0
    source_z=max(.82,mesh.GetBounds()[5]+.08)
    for species,origin,direction in sources:
        point=np.array([*origin,source_z]);v=direction.copy();path=[point.tolist()];hit=False
        for bounce in range(64):
            ts=np.full(3,np.inf)
            for axis in (0,1):
                if abs(v[axis])>1e-12:ts[axis]=((1.75 if v[axis]>0 else -1.75)-point[axis])/v[axis]
            ts[2]=((-5 if v[2]<0 else source_z+.1)-point[2])/v[2] if abs(v[2])>1e-12 else np.inf
            axis=int(np.argmin(ts));distance=ts[axis];end=point+distance*v
            t=vtk.mutable(0.);x=[0.,0.,0.];pc=[0.,0.,0.];sub=vtk.mutable(0);cid=vtk.mutable(0)
            if locator.IntersectWithLine(point,end,1e-8,t,x,pc,sub,cid,cell):
                path.append(list(x));hit=True;hit_count[species]+=1;break
            path.append(end.tolist())
            if axis==2:break
            boundaries+=1;v[axis]*=-1;point=end+v*1e-7
        if not hit:miss+=1
        # Thin-slab projection keeps the visible path close to the displayed slice.
        if hit and max(abs(a[1]) for a in path)<.16 and sum(a['species']==species for a in saved)<(160 if species=='ion' else 60):
            saved.append({'species':species,'points':np.round(path,7).tolist(),'source_direction':direction.tolist(),'first_surface_hit':True})
    assert hit_count['ion']>4000 and len(saved)>30,(idx,hit_count,len(saved))
    record={'tag':h['tag'],'cycle':h['cycle'],'phase':h['phase'],'paths':saved,'hits':hit_count,'misses_or_limit':miss,'boundary_reflections':boundaries,'source_mesh_sha256':hashlib.sha256(file.read_bytes()).hexdigest()}
    records.append(record)
    (target/'progress.json').write_text(json.dumps({'completed':idx+1,'total':len(history),'wall_s':time.monotonic()-start}),encoding='utf-8')
    print(json.dumps({'state':idx,'paths':len(saved),'hits':hit_count}),flush=True)
result={'method':'New Monte Carlo source samples; exact VTK segment/3D-triangle intersections; reflective lateral boundaries; display stops at FIRST surface collision. No surface reflection paths, field dynamics or electron model.',
 'ion_pdf_solid_angle':'proportional to cos(theta)^1000; uniform source position and azimuth',
 'neutral_pdf_solid_angle':'cos(theta), uniform source position and azimuth',
 'display_selection':'Paths entirely inside |y| < 0.16 um, projected to x-z. Display speed/count are not physical.',
 'source_counts':{'ion':4096,'neutral':2048},'seed':20261204,'states':records,'wall_s':time.monotonic()-start,'affinity':p.cpu_affinity(),
 'scope':'Independent trajectory diagnostic on saved geometries; does not feed back into the etch calculation.',
 'reference':'https://github.com/ViennaTools/ViennaPS/blob/v4.7.0/include/viennaps/models/psMultiParticleProcess.hpp'}
(target/'paths.json').write_text(json.dumps(result,separators=(',',':')),encoding='utf-8')
print(json.dumps({'complete':True,'states':len(records),'seconds':result['wall_s']}),flush=True)
