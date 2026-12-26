from guard import *
import calendar,concurrent.futures as cf,threading
import pyarrow.parquet as pq,io
cache=Path(__file__).resolve().parent.parent/'micro_run'/'raw'
sources={'EURUSD':'dfe276cc646748bc959aea1eece17f5eaafc69dc','USDJPY':'d2082fac650f3cf5e05c2d9224f26dee0be3bf65'}
def jobs():
    for y in range(2016,2026):
        for m in range(1,13):
            for pair,rev in sources.items():
                repo='OANDA_'+pair+'_'+pair
                name=f'{repo}_5_{y}-{m:02}-01_to_{y}-{m:02}-{calendar.monthrange(y,m)[1]}.parquet'
                yield name,'https://huggingface.co/datasets/bunqi/'+repo+'/resolve/'+rev+'/5/'+name
def get(job):
    name,url=job
    if (R/'raw'/name).is_file():return name,None
    if (cache/name).exists():
        buf=(cache/name).read_bytes()
        if buf[:4]==buf[-4:]==b'PAR1':return name,buf
    for i in range(3):
        a=subprocess.run(['curl.exe','--fail','--location','--silent','--show-error','--max-time','35',url+('?download=true' if i==1 else '')],capture_output=True)
        if b'429' in a.stderr:raise RuntimeError('rate limit')
        if not a.returncode and a.stdout[:4]==a.stdout[-4:]==b'PAR1':return name,a.stdout
        time.sleep(1+i)
    print('missing',name,a.stderr[:80],flush=True)
    return name,None
if __name__=='__main__':
    jobs0=list(jobs())
    with cf.ThreadPoolExecutor(4) as pool:
        for start in range(0,len(jobs0),16):
            guard()
            for name,buf in pool.map(get,jobs0[start:start+16]):
                if buf is None:continue
                assert pq.ParquetFile(io.BytesIO(buf)).metadata.num_rows>0
                with (R/'raw'/name).open('xb') as f:f.write(buf)
            print('months',len(list((R/'raw').glob('*.parquet'))),flush=True)

