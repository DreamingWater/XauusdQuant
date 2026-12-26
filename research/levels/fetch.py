from guard import *
import concurrent.futures as cf,io,pyarrow.parquet as pq
def fetch(m):
    fn=R/'raw'/(m+'.parquet')
    if fn.exists():return
    url='https://huggingface.co/datasets/Henrik404/dukascopy-ticks/resolve/5b39dfc0a8f0eb7196bf092807aba9a15912d54a/data/XAGUSD/XAGUSD_'+m+'.parquet'
    for tail in ['','?download=true','']:
        a=subprocess.run(['curl.exe','--silent','--show-error','--fail','--location','--max-time','55',url+tail],capture_output=True)
        if b'429' in a.stderr:raise RuntimeError('limit')
        if a.returncode==0 and a.stdout[:4]==a.stdout[-4:]==b'PAR1':
            q=pq.ParquetFile(io.BytesIO(a.stdout))
            if m=='2016-01':print(q.schema,q.read_row_group(0).slice(0,1).to_pydict())
            return fn,a.stdout
        time.sleep(1)
    print('missing',m,a.stderr[:100])
months=[f'{y}-{m:02}' for y in range(2016,2026) for m in range(1,13)]
for i in range(0,120,12):
    guard()
    with cf.ThreadPoolExecutor(4) as pool:
        for res in pool.map(fetch,months[i:i+12]):
            if res:
                with res[0].open('xb') as f:f.write(res[1])
                time.sleep(.25)
    print(i+12,len(list((R/'raw').glob('*.parquet'))))
guard()
