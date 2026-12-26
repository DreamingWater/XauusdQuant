from maps import *
import maps,eval_levels as ev
def choose(exact):
 maps.R=ev.R=R/'exact' if exact else R
def run():
 import msvcrt
 guard();lock=open(R/'analysis.lock','a+b');msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 for flag in [False,True]:
  choose(flag)
  for k in TF[::-1]:
   if len(list(maps.R.glob(k+'_*.parquet')))==10:
    guard();database(k)
  if all((maps.R/f'map-{k}.parquet').exists() for k in TF):
   for k in TF[::-1]:
    if not (maps.R/f'out-{k}.parquet').exists():guard();ev.evaluate(k)
if __name__=='__main__':run()
