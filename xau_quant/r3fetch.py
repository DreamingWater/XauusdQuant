"""Download historical hourly files only for identified development outages."""
from pathlib import Path
from datetime import datetime,timedelta
from concurrent.futures import ThreadPoolExecutor
import csv,subprocess,lzma,time,threading
halt=threading.Event()
base=Path(__file__).resolve().parents[1]/'r3_run'
hours=set()
for row in csv.DictReader((base/'gaps.csv').open()):
    a=datetime.fromisoformat(row['start']).replace(tzinfo=None)
    b=datetime.fromisoformat(row['end']).replace(tzinfo=None)
    assert datetime(2016,1,1)<=a<b<datetime(2026,1,1) and (b-a).total_seconds()<3600
    hours.update([x.replace(minute=0,second=0,microsecond=0) for x in (a,b)])
def fetch(h):
    f=base/(h.strftime('%Y%m%d%H')+'.bi5')
    if f.exists() or halt.is_set():return
    url=f'https://www.dukascopy.com/datafeed/XAUUSD/{h.year}/{h.month-1:02}/{h.day:02}/{h.hour:02}h_ticks.bi5'
    tmp=f.with_suffix('.part')
    for i in range(2):
        if halt.is_set():return
        proc=subprocess.run(['curl.exe','--silent','--fail','--location','--max-time','18',url,'-o',str(tmp),'-w','%{http_code}'],capture_output=True)
        if proc.stdout.strip()==b'429':
            halt.set()
            print('rate limit, stopped',flush=True)
            return
        code=proc.returncode
        if not code:
            try:
                data=lzma.decompress(tmp.read_bytes(),memlimit=256*1024**2)
                if len(data)%20==0:
                    tmp.replace(f);print(f.name,len(data)//20,flush=True);return
            except lzma.LZMAError:pass
        time.sleep(2)
    print('unavailable',f.name,code,flush=True)
if __name__=='__main__':
    print('hours',len(hours),flush=True)
    with ThreadPoolExecutor(1) as pool:list(pool.map(fetch,sorted(hours,reverse=True)))
