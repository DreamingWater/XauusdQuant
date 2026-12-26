from maps import *
import argparse
def make(time=None):
 guard()
 master=R/'exact'
 f=pd.read_parquet(master/'M5.parquet')
 if time:
  times=[pd.to_datetime(time,utc=True)]
  if not f.index.min()<=times[0]<=f.index.max():raise ValueError('请输入已有的2016—2025年UTC时间')
 else:
  dt=f.index[(f.index.hour==15)&(f.index.minute==0)&(f.index.day>=15)]
  times=list(pd.Series(dt).groupby(dt.strftime('%Y%m')).first())
  times.extend(pd.to_datetime(['2025-08-22 15:00','2025-08-25 15:00','2025-08-26 15:00','2025-08-27 15:00'],utc=True))
  times=sorted(set(times))
 fmt='%Y-%m-%d %H:%M'
 data=[dict(time=t.strftime(fmt)) for t in times]
 for k in TF:
  b=pd.read_parquet(master/(k+'.parquet'))
  js=b.index.searchsorted(times,'right')-1
  if min(js)<0:raise ValueError('至少需要一根已收盘日线')
  cols='j side low center high score rank peak strong dist edge events held converted age atr'.split()
  levels=pd.read_parquet(master/f'map-{k}.parquet',columns=cols,filters=[('j','in',list(map(int,js)))])
  for g,j,t in zip(data,js,times):
   sub=b.iloc[max(0,j-89):j+19]
   bars=[[r.Index.strftime(fmt),round(r.open,4),round(r.high,4),round(r.low,4),round(r.close,4)] for r in sub.itertuples()]
   z=levels[levels.j==j]
   assert b.index[j]<=t
   assert not len(z) or ((b.close.iloc[j]-z.center)*z.side>0).all()
   g[k]=dict(b=bars,n=min(int(j)+1,90),z=json.loads(z.to_json(orient='records',double_precision=6)),atr=float(z.atr.iloc[0]) if len(z) else None,stale=(t-b.index[j]).total_seconds()>gaps[k]*60)
 outfile=R/('map-'+times[0].strftime('%Y%m%d-%H%M')+'.html' if time else 'map.html')
 template=(R/'template.html').read_text(encoding='utf-8-sig')
 template=template.replace('<div id=cards>',(R/'inputs.html').read_text(encoding='utf-8-sig')+'<div id=cards>').replace('</script>',(R/'local.js').read_text(encoding='utf-8-sig')+'</script>')
 outfile.write_text(template.replace('__PAYLOAD__',json.dumps(data,separators=(',',':'),allow_nan=False)),encoding='utf8')
 print(outfile,len(data))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--utc');make(p.parse_args().utc)

