"""A native checkpoint must continue the same random stream and particle trajectory."""
import numpy as np
from pic2d import OUT,Q,save_json
from native import Native
rng=np.random.default_rng(41)
e=np.column_stack([rng.uniform(.005,.02,2000),rng.uniform(0,.004,2000),rng.normal(0,8e5,(2000,3))]);i=e.copy();i[:,2:]*=.001
a=Native(e,i,341);g=a.g;dt=1/(8000*13.56e6)
def advance(s,k):
 ne,ni=s.deposit();_,ex,ey=g.solve(Q*(ni-ne),250*np.cos(2*np.pi*k/8000));s.advance(ex,ey,dt,k,20)
for k in range(20):advance(a,k)
ep,ip=a.particles();count,metrics=a.counts();path=OUT/'checkpoint_test_rng.tmp';a.save_rng(path)
b=Native(ep,ip,999);b.restore(path,count[2:],metrics)
for k in range(20,60):advance(a,k);advance(b,k)
ae,ai=a.particles();be,bi=b.particles();assert np.array_equal(ae,be) and np.array_equal(ai,bi)
assert np.array_equal(a.counts()[0],b.counts()[0]);a.close();b.close();path.unlink()
save_json(OUT/'checkpoint_checks.json',{'particle_state_bitwise_equal_after_restart':True,'collision_counts_equal':True,'RNG_and_normal_distribution_cache_restored':True})
print('Exact native restart check passed')
