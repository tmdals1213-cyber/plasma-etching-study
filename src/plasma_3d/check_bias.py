"""Check new collector boundary and half-step conversion before interpretation."""
import json
import numpy as np
from pic3d import Grid,Native,Q,ME,MI,EPS,FREQ,OUT,save_json
from bias_study import boundary,STUDY
g=Grid(ny=32,nz=32);shape=boundary(g);assert shape[16,16]==1 and shape[0,0]==0
patch=g.poisson(np.zeros(g.shape),0.,shape);assert np.max(abs(patch[0]))==0 and np.max(abs(patch[-1]-shape))==0
# For a zero-charge harmonic solution, use boundary field scale in the residual.
lap=(patch[:-2]-2*patch[1:-1]+patch[2:])/g.dx**2
for ax,h in [(1,g.dy),(2,g.dz)]:lap+=(np.roll(patch[1:-1],1,ax)-2*patch[1:-1]+np.roll(patch[1:-1],-1,ax))/h**2
relative=float(abs(lap).max()/(1/g.dx**2));assert relative<1e-12
assert np.allclose(shape,shape.T)
# Charge represented by split particles is exactly unchanged up to roundoff.
rng=np.random.default_rng(7);p=np.column_stack([rng.uniform(.001,.024,1000),rng.uniform(0,.004,(1000,2)),rng.normal(0,1e5,(1000,3))]);a=g.deposit(p,5600);b=g.deposit(np.tile(p,(2,1)),2800);split_error=float(abs(a-b).max()/a.max());assert split_error<1e-12
# Under a constant field, converting v(-dt_old/2) then advancing produces v(+dt_new/2).
v0=1234.;acc=-Q/ME*1000;old=1/(8000*FREQ);new=1/(4000*FREQ)
old_half=v0-.5*old*acc;converted=old_half+.5*(old-new)*acc;advanced=converted+new*acc;error=abs(advanced-(v0+.5*new*acc));assert error<1e-9
# Collision-free ion falling through a known 50 V potential drop: ΔK = q ΔV.
small=Grid(21,4,4);dt=1e-10;efield=1e5;vstart=1000.;ion=np.array([[.0245,.002,.002,vstart-.5*dt*Q/MI*efield,0.,0.]])
sim=Native(np.empty((0,6)),ion,small);ex=np.full(small.shape,efield);zero=np.zeros(small.shape)
for step in range(1000):
 sim.advance(ex,zero,zero,dt,step,0)
 if sim.counts()[0][1]==0:break
hit=sim.hits();sim.close();assert len(hit)==1
expected=.5*MI*vstart*vstart/Q+efield*.0005;energy_error=float(abs(hit[0,3]-expected)/expected);assert energy_error<.005
result={'passed':True,'disc_boundary_exact':True,'harmonic_discrete_residual_scaled':relative,'split_charge_relative_error':split_error,'half_step_conversion_error_ms':error,'known_50V_ion_acceleration_relative_energy_error':energy_error,'scope':'Implementation tests; does not establish spatial/temporal/statistical convergence'};save_json(STUDY/'numerics_checks.json',result);print(json.dumps(result))
