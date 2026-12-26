from maps import *
import pyarrow.parquet as pq,struct
def make():
 guard()
 dst=R/'levels.dat'
 with (R/'levels.part').open('wb') as out:
  out.write(b'XAU0D101'+bytes(4096-8));meta={}
  for k in TF:
   b=pd.read_parquet(R/'exact'/f'{k}.parquet')
   file=pq.ParquetFile(R/'exact'/f'map-{k}.parquet')
   v=dict(n=len(b),gap=gaps[k],t=out.tell())
   out.write((b.index.asi8//60000000000).astype('<u4').tobytes())
   cnt=np.zeros(len(b),dtype='int64')
   for batch in file.iter_batches(columns=['j'],use_threads=False):
    np.add.at(cnt,batch.column(0).to_numpy(),1)
   assert cnt.max()<=10
   v['start']=out.tell();out.write(np.r_[0,np.cumsum(cnt)].astype('<u4').tobytes())
   v['bars']=out.tell();out.write(b[['open','high','low','close']].to_numpy(dtype='<f8').tobytes())
   v['levels']=out.tell()
   for batch in file.iter_batches(columns='center low high atr score age held events rank peak strong converted side'.split(),use_threads=False):
    d=batch.to_pandas()
    data=np.empty((len(d),8),dtype='<f4')
    data[:,0:5]=d[['center','low','high','atr','score']].values
    data[:,5]=d.age
    data[:,6]=d.events.astype(int)*1024+d.held
    data[:,7]=d['rank'].astype(int)+16*d.peak+32*d.strong+64*d.converted+128*(d.side==1)
    assert np.isfinite(data).all() and d.held.le(d.events).all()
    out.write(data.tobytes())
   meta[k]=v
   print(k,cnt.sum(),flush=True)
  head=json.dumps(meta).encode('ascii');assert len(head)<4000
  out.seek(8);out.write(struct.pack('<I',len(head))+head)
 (R/'levels.part').replace(dst)
if __name__=='__main__':make()
