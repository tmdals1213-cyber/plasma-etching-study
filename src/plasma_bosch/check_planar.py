"""Flat-interface and checkpoint round-trip checks for the selected CPU engine."""
import os
os.environ['OMP_NUM_THREADS']='4';os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json,time
import numpy as np
import psutil
import viennaps as ps
import viennals as ls
OUT=Path(__file__).resolve().parent
ps.setDimension(3);ls.setDimension(3);ps.setNumThreads(4);ls.setNumThreads(4)
__import__("resources").configure(4)
from resources import configure;configure(4 if "check" in __file__ else 16)
ps.Logger.setLogLevel(ps.LogLevel.ERROR)
g=ps.Domain(.025,1.,1.);ps.MakePlane(g,0.,ps.Material.Si).apply();g.duplicateTopLevelSet(ps.Material.Polymer)
def level(material):
 mesh=ls.Mesh();ls.ToSurfaceMesh(g.getMaterialLevelSet(material),mesh).apply();a=np.asarray(mesh.getNodes());return a
def evolve(kind,t):
 m=ps.MultiParticleProcess();m.addNeutralParticle(.1 if kind=='dep' else {ps.Material.Si:.2,ps.Material.Polymer:.1});m.addIonParticle(1000.)
 def rate(f,mat):
  if kind=='dep':return float(f[1]*.0003125+f[0]*.01)
  if mat==ps.Material.Polymer:return float(-f[1]*.00546875-f[0]*.003)
  return float(-f[1]*.0118125-f[0]*.09)
 m.setRateFunction(rate);p=ps.Process(g,m,t);p.setFluxEngineType(ps.FluxEngineType.CPU_TRIANGLE)
 r=ps.RayTracingParameters();r.raysPerPoint=1024;r.useRandomSeeds=False;r.rngSeed=20261202;p.setParameters(r)
 a=ps.AdvectionParameters();a.timeStepRatio=.1;a.adaptiveTimeStepping=True;p.setParameters(a);p.apply()
evolve('dep',5.)
poly=level(ps.Material.Polymer);measured_top=float(np.median(poly[poly[:,2]>.0025,2]));expected_top=.0103125*5
assert abs(measured_top-expected_top)<.008,(measured_top,expected_top)
si_before=level(ps.Material.Si);assert abs(np.median(si_before[:,2]))<.001
checkpoint=OUT/'planar_check.vpsd';ps.Writer(g,str(checkpoint)).apply();copy=ps.Domain();ps.Reader(copy,str(checkpoint)).apply()
m=ls.Mesh();ls.ToSurfaceMesh(copy.getMaterialLevelSet(ps.Material.Si),m).apply();roundtrip=np.asarray(m.getNodes());assert np.array_equal(si_before,roundtrip)
evolve('etch',11.)
si=level(ps.Material.Si);depth=float(-np.median(si[:,2]));expected_depth=(11-expected_top/(.00546875+.003))*(.0118125+.09)
assert abs(depth-expected_depth)<.06,(depth,expected_depth)
result={'stage':'passed','engine':'CPU_TRIANGLE','grid_um':.025,'deposited_top_um':measured_top,'expected_flat_deposition_um':expected_top,'centre_flat_etch_um':depth,'expected_after_film_clear_um':expected_depth,'Si_unchanged_during_deposition':True,'domain_restart_exact_geometry':True,'scope':'Flat-rate and interface/restart checks, not experimental validation; MC flux and interface discretization tolerances explicit.'}
(OUT/'planar_checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
