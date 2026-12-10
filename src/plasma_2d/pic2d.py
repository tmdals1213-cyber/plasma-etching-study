"""Bounded 2D3V electrostatic Ar PIC/MCC prototype, not a production etch solver.

New implementation of 2D CIC and periodic/Dirichlet finite-difference Poisson.
Ar cross-section fits and collision kinematics adapted from eduPIC, Donko et al.
PSST 30 095017 (2021), doi:10.1088/1361-6595/ac0b55, GPL-3.0.
This derivative solver is distributed under GPL-3.0; see UPSTREAM_LICENSE.
"""
from pathlib import Path
import argparse, datetime, hashlib, json, os, time, traceback
import numpy as np
from scipy.fft import dst, idst, rfft, irfft

Q=1.60217662e-19;ME=9.10938356e-31;MI=6.63352090e-26
EPS=8.85418781e-12;KB=1.38064852e-23;FREQ=13.56e6
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]

def save_json(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
    for _ in range(100):
        try:os.replace(tmp,path);return
        except PermissionError:time.sleep(.02)
    raise RuntimeError('Cannot publish status')

class Grid:
    def __init__(self,nx=201,ny=32,lx=.025,ly=.004,depth=.025):
        self.nx=nx;self.ny=ny;self.lx=lx;self.ly=ly;self.depth=depth
        self.dx=lx/(nx-1);self.dy=ly/ny
        self.volume=np.full((nx,ny),self.dx*self.dy*depth);self.volume[[0,-1]]*=.5
        k=np.arange(1,nx-1)[:,None];m=np.arange(ny//2+1)[None,:]
        self.eigen=-4*np.sin(np.pi*k/(2*(nx-1)))**2/self.dx**2-4*np.sin(np.pi*m/ny)**2/self.dy**2
    def weights(self,p):
        sx=p[:,0]/self.dx;ix=np.minimum(sx.astype(int),self.nx-2);ax=sx-ix
        sy=np.mod(p[:,1],self.ly)/self.dy;iy=sy.astype(int)%self.ny;ay=sy-np.floor(sy)
        ids=(ix*self.ny+iy,ix*self.ny+(iy+1)%self.ny,(ix+1)*self.ny+iy,(ix+1)*self.ny+(iy+1)%self.ny)
        weights=((1-ax)*(1-ay),(1-ax)*ay,ax*(1-ay),ax*ay)
        return ids,weights
    def deposit(self,p,weight):
        ids,weights=self.weights(p);n=np.zeros(self.nx*self.ny)
        for i,w in zip(ids,weights):n+=np.bincount(i,weights=w,minlength=len(n))
        return n.reshape(self.nx,self.ny)*weight/self.volume
    def gather(self,p,field):
        ids,weights=self.weights(p);flat=field.ravel()
        return sum(flat[i]*w for i,w in zip(ids,weights))
    def solve(self,rho,voltage):
        rhs=-rho[1:-1]/EPS
        coeff=rfft(dst(rhs,type=1,axis=0,norm='ortho'),axis=1,norm='ortho')/self.eigen
        phi=np.zeros_like(rho)
        phi[1:-1]=idst(irfft(coeff,n=self.ny,axis=1,norm='ortho'),type=1,axis=0,norm='ortho')
        phi+=voltage*(1-np.linspace(0,1,self.nx))[:,None]
        ex=-np.gradient(phi,self.dx,axis=0,edge_order=2)
        ey=-(np.roll(phi,-1,axis=1)-np.roll(phi,1,axis=1))/(2*self.dy)
        return phi,ex,ey
    def residual(self,phi,rho):
        lap=(phi[:-2]-2*phi[1:-1]+phi[2:])/self.dx**2
        lap+=(np.roll(phi[1:-1],1,axis=1)-2*phi[1:-1]+np.roll(phi[1:-1],-1,axis=1))/self.dy**2
        rhs=-rho[1:-1]/EPS
        return float(np.max(abs(lap-rhs))/max(1,np.max(abs(rhs))))

def rotate(u,cosine,azimuth):
    """Rotate a unit incoming direction by the specified polar/azimuth angles."""
    ref=np.zeros_like(u);ref[:,2]=1;ref[abs(u[:,2])>.9]=[0,1,0]
    a=np.cross(u,ref);a/=np.linalg.norm(a,axis=1)[:,None];b=np.cross(u,a)
    sine=np.sqrt(np.maximum(0,1-cosine*cosine))
    return u*cosine[:,None]+sine[:,None]*(a*np.cos(azimuth)[:,None]+b*np.sin(azimuth)[:,None])

class Collisions:
    def __init__(self,rng,pressure=10,temperature=350):
        self.rng=rng;self.temperature=temperature;self.ng=pressure/(KB*temperature)
        self.thermal=np.sqrt(KB*temperature/MI);self.counts=np.zeros(5,dtype=np.int64)
        en=np.maximum(np.arange(1000000)*.001,.001)
        elastic=abs(6/(1+en/.1+(en/.6)**2)**3.3-1.1*en**1.4/(1+(en/15)**1.2)/np.sqrt(1+(en/5.5)**2.5+(en/60)**4.1))+.05/(1+en/10)**2+.01*en**3/(1+(en/12)**6)
        de=np.maximum(en-11.5,0);exc=.034*de**1.1*(1+(en/15)**2.8)/(1+(en/23)**5.5)+.023*de/(1+en/80)**1.9
        de=np.maximum(en-15.8,0);ion=970*de/(70+en)**2+.06*de**2*np.exp(-en/9)
        self.se=np.array([elastic,exc,ion])*1e-20
        lab=2*en;mom=1.15e-18*lab**(-.1)*(1+.015/lab)**.6
        iso=2e-19*lab**(-.5)/(1+lab)+3e-19*lab/(1+lab/3)**2
        self.si=np.array([iso,(mom-iso)/2]);assert np.all(self.si>=0)
        self.max_probability=0.;self.max_energy=0.
    def indices(self,en):
        if len(en):self.max_energy=max(self.max_energy,float(en.max()))
        if np.any(en>=999.999):raise RuntimeError('Collision table energy exceeded; do not silently clamp')
        return np.minimum((en/.001+.5).astype(int),999999)
    def electrons(self,e,dt):
        speed=np.linalg.norm(e[:,2:],axis=1);energy=.5*ME*speed**2/Q
        ix=self.indices(energy);cs=self.se[:,ix];total=cs.sum(axis=0)
        probability=-np.expm1(-self.ng*speed*total*dt)
        if len(probability):self.max_probability=max(self.max_probability,float(probability.max()))
        selected=np.flatnonzero(self.rng.random(len(e))<probability)
        if not len(selected):return e,np.empty((0,5))
        chosen=self.rng.random(len(selected))*total[selected]
        kind=(chosen>=cs[0,selected]).astype(int)+(chosen>=cs[:2,selected].sum(axis=0)).astype(int)
        for k in range(3):self.counts[k]+=np.count_nonzero(kind==k)
        v=e[selected,2:].copy();g=speed[selected];u=v/g[:,None];com=v*(ME/(ME+MI));factor=MI/(ME+MI)
        remaining=np.maximum(0,energy[selected]-np.choose(kind,[0.,11.5,15.8]))
        cosine=1-2*self.rng.random(len(selected));azimuth=2*np.pi*self.rng.random(len(selected))
        iz=np.flatnonzero(kind==2);new_ions=np.empty((0,5));new_e=np.empty((0,5))
        if len(iz):
            available=remaining[iz].copy()
            ejected=10*np.tan(self.rng.random(len(iz))*np.arctan(available/20))
            remaining[iz]=available-ejected
            cosine[iz]=np.sqrt(remaining[iz]/available)
            direction=rotate(u[iz],np.sqrt(ejected/available),azimuth[iz]+np.pi)
            new_e=np.column_stack([e[selected[iz],:2],com[iz]+factor*np.sqrt(2*Q*ejected/ME)[:,None]*direction])
            new_ions=np.column_stack([e[selected[iz],:2],self.rng.normal(0,self.thermal,(len(iz),3))])
        direction=rotate(u,cosine,azimuth)
        e[selected,2:]=com+factor*np.sqrt(2*Q*remaining/ME)[:,None]*direction
        return np.concatenate([e,new_e]),new_ions
    def ions(self,i,dt):
        neutral=self.rng.normal(0,self.thermal,(len(i),3));relative=i[:,2:]-neutral
        speed=np.linalg.norm(relative,axis=1);energy=.25*MI*speed**2/Q
        cs=self.si[:,self.indices(energy)];total=cs.sum(axis=0)
        probability=-np.expm1(-self.ng*speed*total*dt)
        if len(probability):self.max_probability=max(self.max_probability,float(probability.max()))
        selected=np.flatnonzero(self.rng.random(len(i))<probability)
        if not len(selected):return i
        isotropic=self.rng.random(len(selected))<cs[0,selected]/total[selected]
        self.counts[3]+=isotropic.sum();self.counts[4]+=np.count_nonzero(~isotropic)
        cosine=np.where(isotropic,1-2*self.rng.random(len(selected)),-1.)
        direction=rotate(relative[selected]/speed[selected,None],cosine,2*np.pi*self.rng.random(len(selected)))
        i[selected,2:]=.5*(i[selected,2:]+neutral[selected])+.5*speed[selected,None]*direction
        return i

def load_seed(grid,rng):
    path=Path(os.environ.get('EDUPIC_CHECKPOINT',str(ROOT/'inputs/edupic/picdata.bin')));raw=path.read_bytes()
    accepted=json.loads(path.with_name('accepted_checkpoint.json').read_text())
    assert hashlib.sha256(raw).hexdigest()==accepted['sha256'] and accepted['cycles']==3021
    data=np.frombuffer(raw,dtype='<f8');ne=int(data[2]);offset=3+4*ne;ni=int(data[offset])
    e=data[3:offset].reshape(4,ne).T.copy();i=data[offset+1:].reshape(4,ni).T.copy()
    def lift(a):
        # 5% transverse density modulation: invert the analytic periodic CDF.
        uniform=rng.random(len(a));z=uniform.copy()
        for _ in range(6):z-=(z+.05*np.sin(2*np.pi*z)/(2*np.pi)-uniform)/(1+.05*np.cos(2*np.pi*z))
        return np.column_stack([a[:,0],z*grid.ly,a[:,1:]])
    return lift(e),lift(i),accepted

def run(steps=2000,per_rf=8000,seed=20261202):
    OUT.mkdir(exist_ok=True);rng=np.random.default_rng(seed);g=Grid();mcc=Collisions(rng)
    e,i,source=load_seed(g,rng);weight=7e4;dt=1/(FREQ*per_rf)
    initial=[len(e),len(i)];absorbed=np.zeros((2,2),dtype=np.int64)
    grounded_energy=[];grounded_angle=[];grounded_y=[];hist=[];frames=[];started=time.perf_counter()
    manifest={'model':'2D3V electrostatic PIC-MCC prototype','grid':[g.nx,g.ny], 'domain_m':[g.lx,g.ly],
      'boundary':'x=0: 250 cos(2 pi f t) V; x=L: 0 V; y periodic; absorbing x electrodes',
      'pressure_Pa':10,'gas_K':350,'RF_Hz':FREQ,'dt_s':dt,'target_steps':steps,'target_RF_cycles':steps/per_rf,
      'macroparticle_weight':weight,'extrusion_depth_m':g.depth,'seed':seed,'source_1d':source,
      'initialization':'1D saved x and velocity distributions lifted into periodic y with 5% cosine density modulation. Velocities treated as initial physical samples, not an exact restart.',
      'collision_model':'eduPIC Ar fits; e elastic/excitation/ionization; ion isotropic/backscattering; fixed neutral background',
      'limits':['short transient implementation pilot, not steady state','new 2D grid/time/particle convergence pending','periodic strip, not full chamber geometry','no surface chemistry or calibrated etch','no independent energy-balance validation'],
      'source_code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    save_json(OUT/'manifest.json',manifest)
    def publish(stage,step,**extra):
        save_json(OUT/'status.json',{'stage':stage,'pid':os.getpid(),'updated':datetime.datetime.now().astimezone().isoformat(),
          'step':step,'target_steps':steps,'RF_cycles':step/per_rf,'electrons':len(e),'ions':len(i),
          'wall_seconds':time.perf_counter()-started,**extra})
    ne=g.deposit(e,weight);ni=g.deposit(i,weight);phi,ex,ey=g.solve(Q*(ni-ne),250)
    # Leapfrog starts from synchronized sample velocities.
    for p,charge,mass in [(e,-Q,ME),(i,Q,MI)]:
        p[:,2]-=.5*dt*charge/mass*g.gather(p,ex);p[:,3]-=.5*dt*charge/mass*g.gather(p,ey)
    max_residual=0.;max_charge_error=0.;max_cell_crossing=0.;max_omega_dt=0.;density_change=0.
    first_density=ne.copy();save_every=max(1,steps//80)
    publish('running',0)
    try:
        for step in range(steps+1):
            ne=g.deposit(e,weight);ni=g.deposit(i,weight);rho=Q*(ni-ne)
            phi,ex,ey=g.solve(rho,250*np.cos(2*np.pi*step/per_rf))
            if step%save_every==0 or step==steps:
                residual=g.residual(phi,rho);max_residual=max(max_residual,residual)
                charge_error=max(abs((ne*g.volume).sum()/weight-len(e)),abs((ni*g.volume).sum()/weight-len(i)))
                max_charge_error=max(max_charge_error,float(charge_error))
                omega_dt=float(np.sqrt(ne.max()*Q**2/(ME*EPS))*dt);max_omega_dt=max(max_omega_dt,omega_dt)
                assert residual<1e-9 and charge_error<1e-6
                assert all(np.isfinite(a).all() for a in (e,i,ne,ni,phi,ex,ey))
                assert len(e)==initial[0]+int(mcc.counts[2])-int(absorbed[0].sum())
                assert len(i)==initial[1]+int(mcc.counts[2])-int(absorbed[1].sum())
                density_change=float(np.linalg.norm(ne-first_density)/np.linalg.norm(first_density))
                hist.append([step,step*dt,len(e),len(i),residual,omega_dt,*mcc.counts.tolist()])
                frames.append((step,ne.astype('float32'),ni.astype('float32'),phi.astype('float32'),ex.astype('float32'),ey.astype('float32')))
                publish('running',step,poisson_residual=residual,ionizations=int(mcc.counts[2]),density_relative_change=density_change)
            if step==steps:break
            for species,(p,charge,mass) in enumerate([(e,-Q,ME),(i,Q,MI)]):
                p[:,2]+=dt*charge/mass*g.gather(p,ex);p[:,3]+=dt*charge/mass*g.gather(p,ey)
                if species==0:max_cell_crossing=max(max_cell_crossing,float(np.max(np.maximum(abs(p[:,2])*dt/g.dx,abs(p[:,3])*dt/g.dy))))
                p[:,0]+=dt*p[:,2];p[:,1]=(p[:,1]+dt*p[:,3])%g.ly
                lower=p[:,0]<=0;upper=p[:,0]>=g.lx;absorbed[species]+=[lower.sum(),upper.sum()]
                if species==1 and upper.any():
                    hit=p[upper];grounded_energy.extend((.5*MI*np.sum(hit[:,2:]**2,axis=1)/Q).tolist())
                    grounded_angle.extend(np.degrees(np.arctan2(np.linalg.norm(hit[:,3:],axis=1),hit[:,2])).tolist())
                    grounded_y.extend(hit[:,1].tolist())
                retained=p[~(lower|upper)]
                if species==0:e=retained
                else:i=retained
            e,newions=mcc.electrons(e,dt);i=np.concatenate([i,newions]);i=mcc.ions(i,dt)
            if len(e)>500000 or len(i)>500000:raise RuntimeError('Pilot particle budget exceeded')
            if time.perf_counter()-started>900:raise RuntimeError('15-minute pilot wall-time budget exceeded')
        arrays={'step':np.array([a[0] for a in frames])}
        for k,name in enumerate(['ne','ni','phi','ex','ey'],1):arrays[name]=np.stack([a[k] for a in frames])
        np.savez_compressed(OUT/'fields.npz',**arrays)
        np.savez_compressed(OUT/'particles_final.npz',electrons=e,ions=i)
        np.savez_compressed(OUT/'grounded_ion_hits.npz',energy_eV=grounded_energy,angle_deg=grounded_angle,y_m=grounded_y)
        np.savetxt(OUT/'history.csv',hist,delimiter=',',header='step,time_s,electrons,ions,poisson_residual,omega_pe_dt,e_elastic,e_excitation,e_ionization,i_isotropic,i_backscatter',comments='')
        report={'stage':'pilot_complete','RF_cycles':steps/per_rf,'physical_time_ns':steps*dt*1e9,'wall_seconds':time.perf_counter()-started,
          'initial_particles':initial,'final_particles':[len(e),len(i)],'collision_counts':mcc.counts.tolist(),
          'absorbed_electrons_powered_grounded':absorbed[0].tolist(),'absorbed_ions_powered_grounded':absorbed[1].tolist(),
          'particle_balance_exact':True,'max_CIC_count_error':max_charge_error,'max_Poisson_relative_residual':max_residual,
          'max_observed_omega_pe_dt':max_omega_dt,'max_electron_cell_crossing_per_step':max_cell_crossing,
          'max_collision_probability':mcc.max_probability,'collision_table_max_encountered_energy_eV':mcc.max_energy,
          'electron_density_relative_change':density_change,'transverse_E_rms_Vm':float(np.sqrt(np.mean(ey**2))),
          'grounded_ion_samples':len(grounded_energy),'qualification':'implementation pilot only; not a statistically converged ion distribution or validated etch prediction'}
        save_json(OUT/'report.json',report);save_json(OUT/'rng_final.json',rng.bit_generator.state)
        publish('pilot_complete',steps,report=report);print(json.dumps(report,indent=2),flush=True)
    except Exception as error:
        publish('failed',step,error=str(error));raise

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--steps',type=int,default=2000);parser.add_argument('--steps-per-rf',type=int,default=8000)
    args=parser.parse_args();run(args.steps,args.steps_per_rf)
