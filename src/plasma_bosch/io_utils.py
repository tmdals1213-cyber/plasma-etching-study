"""Atomic JSON publication with bounded retries for Windows reader locks."""
from pathlib import Path
import json,os,time,uuid,warnings

def save_json(path,obj,*,best_effort=False,timeout=3.):
    path=Path(path)
    # Serialize first: bad scientific data (NaN, etc.) is never silently skipped.
    payload=json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)
    tmp=path.with_name(path.name+f'.{os.getpid()}.{uuid.uuid4().hex}.tmp')
    deadline=time.monotonic()+timeout;delay=.005
    try:
        tmp.write_text(payload,encoding='utf-8')
        while True:
            try:
                os.replace(tmp,path)
                return True
            except OSError as exc:
                if getattr(exc,'winerror',None) not in (5,32,33):raise
                if time.monotonic()>=deadline:raise
                time.sleep(min(delay,max(0,deadline-time.monotonic())))
                delay=min(.1,delay*2)
    except OSError as exc:
        if not best_effort:raise
        # Status is telemetry. A retained older status must not kill a solver.
        warnings.warn(f'Status publication deferred: {path.name}: {exc}',RuntimeWarning)
        return False
    finally:
        try:tmp.unlink(missing_ok=True)
        except OSError:pass
