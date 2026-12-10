from pathlib import Path
import json
import numpy as np
from pic3d import Grid,Native,EPS,Q,ME,MI,OUT
g=Grid(25,8,10);rng=np.random.default_rng(35)
x=np.arange(g.nx)[:,None,None]/(g.nx-1);y=np.arange(g.ny)[None,:,None]/g.ny;z=np.arange(g.nz)[None,None,:]/g.nz
exact=np.sin(3*np.pi*x)*np.cos(2*np.pi*y)*np.cos(4*np.pi*z)
eigen=-4*(np.sin(3*np.pi/(2*(g.nx-1)))**2/g.dx**2+np.sin(np.pi/g.ny)**2/g.dy**2+np.sin(2*np.pi/g.nz)**2/g.dz**2)
rho=-EPS*eigen*exact;phi,*_=g.solve(rho,0)
mode_error=float(abs(phi-exact).max());assert mode_error<1e-12
phi,*_=g.solve(rho,250,.15);residual=g.residual(phi,rho);assert residual<1e-10
e=np.column_stack([rng.uniform(.001,.024,500),rng.uniform(0,g.ly,500),rng.uniform(0,g.lz,500),rng.normal(0,1e4,(500,3))]);i=e[:300].copy()
sim=Native(e,i,g);ne,ni=sim.deposit();deposit_error=float(abs(ne-g.deposit(e,sim.weight)).max()/ne.max());assert deposit_error<1e-12
charge_error=abs((ne*g.volume).sum()/sim.weight-len(e));assert charge_error<1e-9
fields=[rng.normal(0,100,g.shape) for _ in range(3)];dt=1e-11;expected=e.copy()
for k,f in enumerate(fields):expected[:,3+k]+=dt*(-Q/ME)*g.gather(e,f)
expected[:,:3]+=dt*expected[:,3:];expected[:,1]%=g.ly;expected[:,2]%=g.lz
sim.advance(*fields,dt,0,0);actual,_=sim.particles();push_error=float(abs(actual-expected).max());assert push_error<1e-9
sim.close()
# Uniform lateral source reduces exactly to the independently implemented 2D solver.
from pic2d import Grid as Grid2D
g2=Grid2D(nx=g.nx,ny=g.ny,lx=g.lx,ly=g.ly);r2=rng.normal(0,1e-4,(g.nx,g.ny));r3=np.repeat(r2[:,:,None],g.nz,axis=2)
p2,ex2,ey2=g2.solve(r2,147);p3,ex3,ey3,ez3=g.solve(r3,147)
reduction_error=float(abs(p3-p2[:,:,None]).max());assert reduction_error<1e-9 and abs(ez3).max()<1e-9
# Collision-created particles preserve the third coordinate and conserve population accounting.
e[:,3:]=rng.normal(0,2e6,(len(e),3));sim=Native(e,i,g);initial=np.array([len(e),len(i)])
for step in range(100):
 ne,ni=sim.deposit();_,ex,ey,ez=g.solve(Q*(ni-ne),20,.1);sim.advance(ex,ey,ez,dt,step)
n,m=sim.counts();assert n[0]==initial[0]+n[4]-n[7]-n[8] and n[1]==initial[1]+n[4]-n[9]-n[10]
assert n[4]>0
assert all(np.isfinite(a).all() for a in sim.particles());sim.close()
result={'passed':True,'manufactured_mode_max_error_V':mode_error,'poisson_relative_residual':residual,'CIC_native_python_relative_error':deposit_error,'charge_particles_error':float(charge_error),'three_axis_push_max_error':push_error,'uniform_z_reduction_to_2D_max_error_V':reduction_error,'population_balance':True,'ionization_events_in_test':int(n[4])}
(OUT/'numerics_checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
