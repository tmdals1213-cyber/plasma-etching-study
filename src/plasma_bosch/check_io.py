"""Exercise the real Windows deny-delete lock that interrupted status updates."""
from pathlib import Path
import ctypes,json,threading,time,tempfile,warnings
from ctypes import wintypes
from io_utils import save_json
OUT=Path(__file__).resolve().parent
k=ctypes.WinDLL('kernel32',use_last_error=True)
k.CreateFileW.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,ctypes.c_void_p,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
k.CreateFileW.restype=wintypes.HANDLE;k.CloseHandle.argtypes=[wintypes.HANDLE]
def lock(p):
 h=k.CreateFileW(str(p),0x80000000,3,None,3,0x80,None)
 if h==ctypes.c_void_p(-1).value:raise ctypes.WinError(ctypes.get_last_error())
 return h
with tempfile.TemporaryDirectory(prefix='io_check_',dir=OUT) as folder:
 p=Path(folder)/'status.json';save_json(p,{'value':0});h=lock(p)
 t=threading.Timer(.18,lambda:k.CloseHandle(h));t.start();start=time.monotonic()
 assert save_json(p,{'value':1});elapsed=time.monotonic()-start;t.join()
 assert elapsed>=.15 and json.loads(p.read_text())['value']==1
 h=lock(p)
 try:
  with warnings.catch_warnings(record=True) as caught:
   assert save_json(p,{'value':2},best_effort=True,timeout=.03) is False
   assert caught
  assert json.loads(p.read_text())['value']==1
  try:save_json(p,{'value':3},timeout=.03)
  except PermissionError:pass
  else:raise AssertionError('Critical checkpoint writes must fail explicitly')
 finally:k.CloseHandle(h)
 assert save_json(p,{'value':4})
 assert not list(Path(folder).glob('*.tmp'))
result={'stage':'passed','transient_reader_lock_retried':True,'retry_elapsed_seconds':elapsed,'persistent_status_lock_does_not_raise':True,'old_valid_status_retained':True,'critical_write_failure_not_hidden':True,'temporary_files_cleaned':True}
save_json(OUT/'io_checks.json',result);print(json.dumps(result))
