"""3D3V Ar electrostatic PIC-MCC. GPL-3.0; see UPSTREAM_LICENSE.
Coordinates: x = electrode gap, y/z = periodic lateral directions.
"""
from pathlib import Path
import sys,ctypes as C
import numpy as np
from scipy.fft import dst,idst,rfftn,irfftn
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'plasma_2d'))
from pic2d import Q,ME,MI,EPS,FREQ,Collisions,save_json
D=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
I=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')

class Grid:
 def __init__(self,nx=201,ny=16,nz=16,lx=.025,ly=.004,lz=.004):
  self.nx,self.ny,self.nz=nx,ny,nz;self.lx,self.ly,self.lz=lx,ly,lz
  self.dx,self.dy,self.dz=lx/(nx-1),ly/ny,lz/nz;self.shape=(nx,ny,nz)
  self.volume=np.full(self.shape,self.dx*self.dy*self.dz);self.volume[[0,-1]]*=.5
  a=np.arange(1,nx-1)[:,None,None];b=np.arange(ny)[None,:,None];c=np.arange(nz//2+1)[None,None,:]
  self.eigen=-4*(np.sin(np.pi*a/(2*(nx-1)))**2/self.dx**2+np.sin(np.pi*b/ny)**2/self.dy**2+np.sin(np.pi*c/nz)**2/self.dz**2)
  self.unit=np.broadcast_to((1-np.linspace(0,1,nx))[:,None,None],self.shape).copy()
  pattern=np.cos(2*np.pi*np.arange(ny)/ny)[:,None]*np.cos(2*np.pi*np.arange(nz)/nz)[None,:]
  self.pattern=self.poisson(np.zeros(self.shape),pattern,np.zeros((ny,nz)))
 def poisson(self,rho,top,bottom):
  rhs=-rho[1:-1]/EPS;rhs=rhs.copy();rhs[0]-=top/self.dx**2;rhs[-1]-=bottom/self.dx**2
  coeff=rfftn(dst(rhs,type=1,axis=0,norm='ortho'),axes=(1,2),norm='ortho')/self.eigen
  phi=np.empty(self.shape);phi[0]=top;phi[-1]=bottom
  phi[1:-1]=idst(irfftn(coeff,s=(self.ny,self.nz),axes=(1,2),norm='ortho'),type=1,axis=0,norm='ortho')
  return phi
 def solve(self,rho,voltage,modulation=0):
  phi=self.poisson(rho,0.,0.)+voltage*(self.unit+modulation*self.pattern)
  ex=-np.gradient(phi,self.dx,axis=0,edge_order=2)
  ey=-(np.roll(phi,-1,1)-np.roll(phi,1,1))/(2*self.dy)
  ez=-(np.roll(phi,-1,2)-np.roll(phi,1,2))/(2*self.dz)
  return phi,ex,ey,ez
 def residual(self,phi,rho):
  lap=(phi[:-2]-2*phi[1:-1]+phi[2:])/self.dx**2
  for ax,h in [(1,self.dy),(2,self.dz)]:lap+=(np.roll(phi[1:-1],1,ax)-2*phi[1:-1]+np.roll(phi[1:-1],-1,ax))/h**2
  rhs=-rho[1:-1]/EPS
  return float(np.max(abs(lap-rhs))/max(1,np.max(abs(rhs))))
 def weights(self,p):
  xyz=p[:,:3]/[self.dx,self.dy,self.dz];idx=np.floor(xyz).astype(int);idx[:,0]=np.minimum(idx[:,0],self.nx-2);f=xyz-idx
  for a in range(2):
   for b in range(2):
    for c in range(2):
     ids=((idx[:,0]+a)*self.ny+(idx[:,1]+b)%self.ny)*self.nz+(idx[:,2]+c)%self.nz
     yield ids,(f[:,0] if a else 1-f[:,0])*(f[:,1] if b else 1-f[:,1])*(f[:,2] if c else 1-f[:,2])
 def deposit(self,p,weight):
  out=np.zeros(np.prod(self.shape))
  for ids,w in self.weights(p):out+=np.bincount(ids,weights=w,minlength=len(out))
  return out.reshape(self.shape)*weight/self.volume
 def gather(self,p,field):return sum(field.ravel()[ids]*w for ids,w in self.weights(p))

class Native:
 def __init__(self,e,i,g=None,weight=5600.,seed=2026120203):
  self.g=g or Grid();self.weight=weight;lib=C.CDLL(str(OUT/'native_particles.dll'));self.lib=lib
  lib.create.argtypes=[D,C.c_int,D,C.c_int,C.c_ulonglong,C.c_int,C.c_int,C.c_int,C.c_double,C.c_double,C.c_double,C.c_double,D,D];lib.create.restype=C.c_void_p
  lib.destroy.argtypes=[C.c_void_p];lib.deposit.argtypes=[C.c_void_p,D,D]
  lib.advance.argtypes=[C.c_void_p,D,D,D,C.c_double,C.c_longlong,C.c_int];lib.advance.restype=C.c_int
  lib.counts.argtypes=[C.c_void_p,I,D];lib.particles.argtypes=[C.c_void_p,D,D]
  lib.hit_count.argtypes=[C.c_void_p];lib.hit_count.restype=C.c_int;lib.read_hits.argtypes=[C.c_void_p,D]
  self.mcc=Collisions(np.random.default_rng(1));g=self.g
  self.h=lib.create(np.ascontiguousarray(e),len(e),np.ascontiguousarray(i),len(i),seed,g.nx,g.ny,g.nz,g.dx,g.dy,g.dz,weight,np.ascontiguousarray(self.mcc.se),np.ascontiguousarray(self.mcc.si));assert self.h
 def deposit(self):
  a=np.empty(self.g.shape);b=np.empty_like(a);self.lib.deposit(self.h,a,b);return a,b
 def advance(self,ex,ey,ez,dt,step,stride=20):
  code=self.lib.advance(self.h,np.ascontiguousarray(ex),np.ascontiguousarray(ey),np.ascontiguousarray(ez),dt,step,stride)
  if code:raise RuntimeError(f'Native gate {code}')
 def counts(self):
  n=np.empty(11,dtype=np.int64);m=np.empty(3);self.lib.counts(self.h,n,m);return n,m
 def particles(self):
  n,_=self.counts();e=np.empty((int(n[0]),6));i=np.empty((int(n[1]),6));self.lib.particles(self.h,e,i);return e,i
 def hits(self):
  a=np.empty((self.lib.hit_count(self.h),8));self.lib.read_hits(self.h,a);return a
 def close(self):
  if self.h:self.lib.destroy(self.h);self.h=None
