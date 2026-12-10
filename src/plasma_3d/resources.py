"""Apply a bounded CPU policy without machine-specific core identifiers."""
import os
import psutil
def configure(threads=16):
 p=psutil.Process();threads=max(1,min(16,int(threads)))
 try:
  allowed=p.cpu_affinity();p.cpu_affinity(allowed[:threads])
 except (AttributeError,psutil.Error):allowed=list(range(os.cpu_count() or 1))
 try:p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name=='nt' else 10)
 except (AttributeError,psutil.Error):pass
 return allowed[:threads]
