"""ctypes interface to the checked particle kernels; no external runtime dependency."""
from pathlib import Path
import ctypes as C
import numpy as np
from pic2d import Grid,Collisions
OUT=Path(__file__).resolve().parent
D=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
I=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
class Native:
 def __init__(self,e,i,seed=2026120202):
  self.g=Grid();self.lib=C.CDLL(str(OUT/'native_particles.dll'));lib=self.lib
  lib.create.argtypes=[D,C.c_int,D,C.c_int,C.c_ulonglong,C.c_int,C.c_int,C.c_double,C.c_double,C.c_double,C.c_double,D,D];lib.create.restype=C.c_void_p
  lib.destroy.argtypes=[C.c_void_p];lib.deposit.argtypes=[C.c_void_p,D,D]
  lib.advance.argtypes=[C.c_void_p,D,D,C.c_double,C.c_longlong,C.c_int];lib.advance.restype=C.c_int
  lib.counts.argtypes=[C.c_void_p,I,D];lib.hit_count.argtypes=[C.c_void_p];lib.hit_count.restype=C.c_int
  lib.read_hits.argtypes=[C.c_void_p,D];lib.particles.argtypes=[C.c_void_p,D,D]
  lib.rng_save.argtypes=[C.c_void_p,C.c_char_p];lib.rng_save.restype=C.c_int
  lib.rng_load.argtypes=[C.c_void_p,C.c_char_p];lib.rng_load.restype=C.c_int
  lib.restore_counts.argtypes=[C.c_void_p,I,D]
  mcc=Collisions(np.random.default_rng(1));g=self.g
  self.h=lib.create(np.ascontiguousarray(e),len(e),np.ascontiguousarray(i),len(i),seed,g.nx,g.ny,g.dx,g.dy,g.depth,7e4,np.ascontiguousarray(mcc.se),np.ascontiguousarray(mcc.si));assert self.h
 def deposit(self):
  ne=np.empty((self.g.nx,self.g.ny));ni=np.empty_like(ne);self.lib.deposit(self.h,ne,ni);return ne,ni
 def advance(self,ex,ey,dt,step,stride=20):
  code=self.lib.advance(self.h,np.ascontiguousarray(ex),np.ascontiguousarray(ey),dt,step,stride)
  if code:raise RuntimeError(f'Native particle gate failed: code {code}')
 def counts(self):
  n=np.empty(11,dtype=np.int64);m=np.empty(3);self.lib.counts(self.h,n,m);return n,m
 def hits(self):
  a=np.empty((self.lib.hit_count(self.h),7));self.lib.read_hits(self.h,a);return a
 def particles(self):
  n,_=self.counts();e=np.empty((int(n[0]),5));i=np.empty((int(n[1]),5));self.lib.particles(self.h,e,i);return e,i
 def save_rng(self,path):assert self.lib.rng_save(self.h,str(path).encode())==0
 def restore(self,path,counts,metrics):
  assert self.lib.rng_load(self.h,str(path).encode())==0
  self.lib.restore_counts(self.h,np.ascontiguousarray(counts,dtype=np.int64),np.ascontiguousarray(metrics,dtype=np.float64))
 def close(self):
  if self.h:self.lib.destroy(self.h);self.h=None
