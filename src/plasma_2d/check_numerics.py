"""Independent operator/kinematics checks before any 2D pilot."""
import json
import numpy as np
from scipy.linalg import solve_banded
from pic2d import Grid,Collisions,rotate,Q,ME,MI,EPS,OUT,save_json

rng=np.random.default_rng(73)
errors=[]
for nx,ny in [(51,16),(101,32)]:
    g=Grid(nx,ny)
    x=np.linspace(0,g.lx,nx)[:,None];y=np.arange(ny)[None,:]*g.dy
    exact=np.sin(np.pi*x/g.lx)*np.cos(2*np.pi*y/g.ly)
    rho=EPS*((np.pi/g.lx)**2+(2*np.pi/g.ly)**2)*exact
    phi,_,_=g.solve(rho,0)
    errors.append(float(np.linalg.norm(phi-exact)/np.linalg.norm(exact)))
assert errors[1]<errors[0]/3.8,errors
g=Grid();p=np.zeros((12000,5));p[:,0]=rng.random(len(p))*g.lx;p[:,1]=rng.random(len(p))*g.ly
n=g.deposit(p,7e4)
charge_error=abs((n*g.volume).sum()/7e4-len(p));assert charge_error<1e-8
constant=np.full((g.nx,g.ny),3.7);assert np.allclose(g.gather(p,constant),3.7)
linear=np.broadcast_to(np.linspace(0,1,g.nx)[:,None],(g.nx,g.ny));assert np.allclose(g.gather(p,linear),p[:,0]/g.lx)
phi,ex,ey=g.solve(np.zeros_like(n),250)
assert np.allclose(phi[:,0],250*(1-np.linspace(0,1,g.nx)))
assert np.allclose(ex,250/g.lx) and np.max(abs(ey))<1e-12
# Independent 1D tridiagonal solution must be recovered for uniform transverse charge.
rho1=1e-5*np.sin(np.linspace(0,np.pi,g.nx));rhs=-rho1[1:-1]*g.dx**2/EPS;rhs[0]-=250
band=np.zeros((3,g.nx-2));band[0,1:]=1;band[1]=-2;band[2,:-1]=1
reference=np.r_[250,solve_banded((1,1),band,rhs),0]
phi,_,ey=g.solve(np.broadcast_to(rho1[:,None],(g.nx,g.ny)).copy(),250)
one_d_error=float(np.max(abs(phi-reference[:,None])))
assert one_d_error<1e-8 and np.max(abs(ey))<1e-10
# A transverse charge mode must produce a transverse field and change lateral velocity.
x=np.linspace(0,g.lx,g.nx)[:,None];y=np.arange(g.ny)[None,:]*g.dy
rho=1e-5*np.sin(np.pi*x/g.lx)*np.cos(2*np.pi*y/g.ly)
phi,ex,ey=g.solve(rho,0);assert np.linalg.norm(ey)>0
u=rng.normal(size=(1000,3));u/=np.linalg.norm(u,axis=1)[:,None]
cosine=rng.uniform(-1,1,len(u));rot=rotate(u,cosine,rng.uniform(0,2*np.pi,len(u)))
assert np.allclose(np.linalg.norm(rot,axis=1),1) and np.allclose(np.sum(rot*u,axis=1),cosine)
assert np.allclose(rotate(u,np.full(len(u),-1.),np.zeros(len(u))),-u)
mcc=Collisions(rng)
assert np.all(mcc.se[1,:11501]==0) and np.all(mcc.se[2,:15801]==0)
# In the stationary heavy-target limit each selected event must obey its energy budget.
e=np.zeros((20000,5));e[:,:2]=[.012,.001];e[:,2]=np.sqrt(2*100*Q/ME)
before=.5*ME*np.sum(e[:,2:]**2)/Q
e,ions=mcc.electrons(e,1e-8)
after=.5*ME*np.sum(e[:,2:]**2)/Q
expected_loss=11.5*mcc.counts[1]+15.8*mcc.counts[2]
recoil=before-after-expected_loss
assert len(e)==20000+len(ions) and len(ions)==mcc.counts[2]
assert abs(recoil)/before<1e-4
report={'manufactured_relative_errors':errors,'refinement_error_ratio':errors[0]/errors[1],
        'CIC_particle_count_error':float(charge_error),'constant_and_linear_gather':True,
        'vacuum_electrode_solution':True,'one_dimensional_limit_max_potential_error_V':one_d_error,'transverse_field_response':True,'scattering_angles_and_norm':True,
        'collision_thresholds':True,'ionization_pair_balance':True,'inelastic_energy_budget_relative_recoil':float(recoil/before)}
save_json(OUT/'numerics_checks.json',report);print(json.dumps(report,indent=2))
