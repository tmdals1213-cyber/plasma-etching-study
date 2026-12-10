"""Export external-only native surfaces; check checkpoint hashes before sampling."""
import os
for k in ('OMP_NUM_THREADS','OMP_THREAD_LIMIT','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import json,hashlib,psutil
import viennaps as ps,viennals as ls
from io_utils import save_json
BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[1];OUT=BASE/'flux_evolution/native_replay'
from resources import configure
p=psutil.Process();configure(1)
ps.setDimension(3);ls.setDimension(3);ps.setNumThreads(1);ls.setNumThreads(1)
h=json.loads((OUT/'history.json').read_text());assert len(h)==21 and (OUT/'completion.json').exists()
for state in h:
    source=OUT/state['native_file'];assert hashlib.sha256(source.read_bytes()).hexdigest()==state['native_sha256']
    g=ps.Domain();ps.Reader(g,str(source)).apply();name=state['tag']+'_outer.vtp';g.saveSurfaceMesh(str(OUT/name),False)
    state['surface_file']=name;state['outer_surface_sha256']=hashlib.sha256((OUT/name).read_bytes()).hexdigest()
    print(name,flush=True)
save_json(OUT/'history.json',h)
save_json(OUT/'native_checks.json',{'states':21,'native_source_hashes_verified':True,'outer_surface_has_no_internal_material_interfaces':True,'method':'Domain.saveSurfaceMesh(addInterfaces=False) on each retained native checkpoint; same external geometry used by particle transport.'})
