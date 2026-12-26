from maps import *
import struct
def export(keys=TF):
 guard()
 dest=R/('levels.dat' if keys==TF else 'testlevels.dat')
 tmp=dest.with_suffix('.part')
 with tmp.open('wb') as out:
  out.write(b'XAU0D101'+bytes(4096-8));metadata={}
  for k in keys:
   b=pd.read_parquet(R/'exact'/f'{k}.parquet')
   cols='j side center low high atr score rank peak strong converted age events held'.split()
   d=pd.read_parquet(R/'exact'/f'map-{k}.parquet',columns=cols)
   assert d.j.is_monotonic_increasing and (d.events>=d.held).all()
   starts=np.searchsorted(d.j.to_numpy(),np.arange(len(b)+1)).astype('<u4')
   assert np.diff(starts).max()<=10
   times=(b.index.asi8//60000000000).astype('<u4')
   data=np.empty((len(d),8),dtype='<f4')
   data[:,0:5]=d[['center','low','high','atr','score']].values
   data[:,5]=d.age
   data[:,6]=d.events.astype(int)*1024+d.held
   data[:,7]=d['rank'].astype(int)+16*d.peak+32*d.strong+64*d.converted+128*(d.side==1)
   meta=dict(n=len(b),t=out.tell(),gap=gaps[k]);out.write(times.tobytes())
   meta['start']=out.tell();out.write(starts.tobytes())
   meta['bars']=out.tell();out.write(b[['open','high','low','close']].to_numpy(dtype='<f8').tobytes())
   meta['levels']=out.tell();out.write(data.tobytes())
   metadata[k]=meta
   print(k,len(b),len(d),flush=True)
   del d,data,b
  head=json.dumps(metadata).encode('ascii');assert len(head)<4000
  out.seek(8);out.write(struct.pack('<I',len(head))+head)
 tmp.replace(dest)
if __name__=='__main__':export()
