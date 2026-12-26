from analyze import *
import msvcrt
guard()
lock=open(R/'analysis.lock','a+b');msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
for flag in [False,True]:
 choose(flag)
 for k in TF[::-1]:
  deadline=time.time()+2700
  while len(list(maps.R.glob(k+'_*.parquet')))<10:
   if time.time()>deadline:raise TimeoutError(k)
   time.sleep(12)
  guard();database(k)
 for k in TF[::-1]:
  guard();ev.evaluate(k)
  guard();analyze(k,flag)
print('PIPELINE OK')
