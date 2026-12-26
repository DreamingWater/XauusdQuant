"""Fetch only monthly silver M5 shards that are entirely within the development years."""
from .r4data import RAW,MONTHS
import json,subprocess,time,threading,concurrent.futures
z=json.loads((RAW/'xag.meta').read_text(encoding='utf8'))
files={k['rfilename'] for k in z['siblings']}
assert z['sha']=='a4228cf84dc277d0d0fa2cb3926036f26a597643'
stop=threading.Event()
def fetch(m):
    f=f'5/OANDA_XAGUSD_Silver_5_{m.start_time.date()}_to_{m.end_time.date()}.parquet'
    assert f in files and 2016<=m.year<=2025
    dst=RAW/f'XAG{m}.parquet'
    if dst.exists():return
    tmp=dst.with_suffix('.part')
    for suffix in ['', '?download=true','']:
        if stop.is_set():return
        url='https://huggingface.co/datasets/bunqi/OANDA_XAGUSD_Silver/resolve/'+z['sha']+'/'+f+suffix
        r=subprocess.run(['curl.exe','--fail','--location','--silent','--max-time','30',url,'-o',str(tmp),'-w','%{http_code}'],capture_output=True)
        if r.stdout.strip()==b'429':
            stop.set();print('rate limited',flush=True);return
        if r.returncode==0:
            b=tmp.read_bytes()
            if b[:4]==b[-4:]==b'PAR1':
                tmp.replace(dst);print(m,len(b),flush=True);return
        time.sleep(2)
    print('failed',m,r.returncode,r.stdout,flush=True)
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(fetch,MONTHS))
