"""Rasterize section faces; dangling/zero-area linework cannot create strips."""
import numpy as np
from shapely.geometry import MultiLineString,box
from shapely.ops import unary_union,polygonize
from shapely import contains_xy

def material_mask(segments,xs,zs):
    result=np.zeros((len(zs),len(xs)),bool)
    if not segments:return result
    ar=np.asarray(segments,dtype=float).copy()
    swap=(ar[:,0,0]>ar[:,1,0])|((ar[:,0,0]==ar[:,1,0])&(ar[:,0,1]>ar[:,1,1]));ar[swap]=ar[swap,::-1]
    # 1e-10 um rounding only joins round-off-disconnected graph vertices;
    # it is 2.5e8 times smaller than the 25 nm physical grid.
    ar=np.unique(np.round(ar.reshape(-1,4),10),axis=0).reshape(-1,2,2)
    ar=ar[np.linalg.norm(ar[:,1]-ar[:,0],axis=1)>1e-10]
    if not len(ar):return result
    hx=abs(float(xs[1]-xs[0]))/2;hz=abs(float(zs[1]-zs[0]))/2
    domain=box(float(min(xs))-hx,float(min(zs))-hz,float(max(xs))+hx,float(max(zs))+hz)
    lines=MultiLineString(ar.tolist()).intersection(domain)
    faces=list(polygonize(unary_union([lines,domain.boundary])))
    a=ar[:,0];v=ar[:,1]-a
    xx,zz=np.meshgrid(xs,zs)
    for face in faces:
        if face.area<1e-15:continue
        p=face.representative_point();x,z=p.x,p.y
        valid=(abs(v[:,0])>1e-10)&(x>=np.minimum(a[:,0],a[:,0]+v[:,0]))&(x<np.maximum(a[:,0],a[:,0]+v[:,0]))
        crossing=a[valid,1]+(x-a[valid,0])*v[valid,1]/v[valid,0]
        if np.count_nonzero(crossing>z)%2:
            result|=contains_xy(face,xx,zz)
    return result
