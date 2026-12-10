import time,json
import numpy as np
from native import Native
from pic2d import Grid,Q,ME,MI,OUT,save_json
rng=np.random.default_rng(113);g=Grid();e=np.zeros((3000,5));i=e.copy()
for p in [e,i]:p[:,0]=rng.uniform(.002,.023,len(p));p[:,1]=rng.uniform(0,g.ly,len(p));p[:,2:]=rng.normal(0,300,(len(p),3))
s=Native(e,i);ne,ni=s.deposit()
dep_error=float(max(np.max(abs(ne-g.deposit(e,7e4))),np.max(abs(ni-g.deposit(i,7e4))))/max(ne.max(),ni.max()))
assert dep_error<1e-14
x=np.linspace(0,1,g.nx)[:,None];y=np.arange(g.ny)[None,:]/g.ny
ex=np.broadcast_to(1e4*x,(g.nx,g.ny)).copy();ey=np.broadcast_to(1e3*np.sin(2*np.pi*y),(g.nx,g.ny)).copy();dt=1/(13.56e6*8000)
s.advance(ex,ey,dt,2000,0)
for p,q,m in [(e,-Q,ME),(i,Q,MI)]:
 p[:,2]+=dt*q/m*g.gather(p,ex);p[:,3]+=dt*q/m*g.gather(p,ey)
 p[:,0]+=dt*p[:,2];p[:,1]=(p[:,1]+dt*p[:,3])%g.ly
en,inn=s.particles();push_error=float(max(np.max(abs(en-e)),np.max(abs(inn-i))));assert np.allclose(en,e,rtol=1e-13,atol=1e-12) and np.allclose(inn,i,rtol=1e-13,atol=1e-12);s.close()
# Wall intercept must use the crossing point and fraction, not the end-of-step y.
e=np.array([[.012,.002,0.,0.,0.]])
i=np.array([[g.lx-2e-7,.002,1e5,2e4,0.]])
s=Native(e,i);zero=np.zeros((g.nx,g.ny));s.advance(zero,zero,dt,10,0);hit=s.hits();assert len(hit)==1
fraction=2e-7/(dt*1e5);assert abs(hit[0,0]-(10+fraction))<1e-10;assert abs(hit[0,1]-(.002+2e-7*.2))<1e-14;s.close()
# Electron collision energy loss and exact pair balance, all particles far from walls.
e=np.zeros((30000,5));e[:,:2]=[.0125,.002];e[:,2]=np.sqrt(2*100*Q/ME);i=np.zeros((30000,5));i[:,:2]=[.0125,.002]
s=Native(e,i);before=.5*ME*np.sum(e[:,2:]**2)/Q;s.advance(zero,zero,1e-9,0,1);n,_=s.counts();e1,i1=s.particles()
loss=before-.5*ME*np.sum(e1[:,2:]**2)/Q;expected=11.5*n[3]+15.8*n[4]
assert n[0]==len(e)+n[4] and n[1]==len(i)+n[4] and np.sum(n[7:])==0
assert abs(loss-expected)/before<1e-4;s.close()
# Synthetic population for a short integration/population check. The historical
# large-checkpoint performance benchmark is intentionally omitted from this release.
rng=np.random.default_rng(71)
e=np.column_stack([rng.uniform(.005,.02,2000),rng.uniform(0,g.ly,2000),rng.normal(0,5e5,(2000,3))])
i=e.copy();i[:,2:]*=.001
s=Native(e,i);start=time.perf_counter()
for step in range(2000,2200):
 ne,ni=s.deposit();phi,ex,ey=g.solve(Q*(ni-ne),250*np.cos(2*np.pi*step/8000));s.advance(ex,ey,dt,step,20)
elapsed=time.perf_counter()-start;counts,_=s.counts();assert counts[0]==len(e)+counts[4]-counts[7]-counts[8];assert counts[1]==len(i)+counts[4]-counts[9]-counts[10];s.close()
report={'CIC_relative_max_error':dep_error,'collisionless_push_max_absolute_difference':push_error,'wall_crossing_interpolation':True,'ionization_pair_balance':True,'inelastic_energy_budget':True,'synthetic_integration_steps':200,'synthetic_integration_seconds':elapsed,'ion_collision_stride':20,'note':'Synthetic-population check, not a full-size performance benchmark. Collision random streams differ from Python; same physical models, deterministic particle/field operators cross-checked.'}
save_json(OUT/'native_checks.json',report);print(json.dumps(report,indent=2))
