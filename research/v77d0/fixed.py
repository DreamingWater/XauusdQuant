from atrcheck import *
import build
def fixed(job):
 k,y=job
 build.atr_series=exact
 build.R=R/'exact'
 return build.worker((k,y))
if __name__=='__main__':
 import msvcrt
 from concurrent.futures import ProcessPoolExecutor,as_completed
 guard()
 output=R/'exact';output.mkdir(exist_ok=True)
 lock=open(output/'run.lock','a+b');msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 for k in TF:
  path=output/f'{k}.parquet'
  if not path.exists():
   data=(R/path.name).read_bytes()
   with path.open('xb') as f:f.write(data)
  assert path.read_bytes()==(R/path.name).read_bytes()
 jobs=[(k,y) for k in TF[::-1] for y in range(2016,2026) if not (output/f'{k}_{y}.parquet').exists()]
 with ProcessPoolExecutor(max_workers=6) as ex:
  for i,t in enumerate(as_completed([ex.submit(fixed,j) for j in jobs])):
   print(t.result(),flush=True)
   if i%8==7:guard()
