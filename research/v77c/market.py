from pathlib import Path
import pandas as pd,numpy as np,sys,json
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'factor_deep3'))
from guard import guard
guard()
assert pd.Timestamp.now(tz='UTC')<pd.Timestamp('2026-12-19 21:30Z')
html=(R/'viewer.html').read_text(encoding='utf8')
data=json.loads(html.split('const data=')[1].split(',$=')[0])
assert len(data)==4746
d=pd.read_csv(R/'audit.csv').sort_values('decision')
assert np.array_equal(d.uid,[r[0] for r in data]) and np.array_equal(d.h,[r[1] for r in data])
bars={}
for n in [5,15]:
 m=pd.read_parquet(R.parent/f'bars_checked/train_2016_2025/M{n}.parquet')
 assert m.available_utc.dt.year.between(2016,2025).all()
 m=m[m.full_minutes&m.in_23h_window&~m.ambiguous_close&~m.ambiguous_open].set_index('available_utc')
 k=['bid_'+v for v in ['open','high','low','close']]
 a=m[k]
 assert a.index.is_unique
 t=pd.to_datetime(d.decision,unit='ms',utc=True).dt.floor(f'{n}min')
 index=pd.to_datetime((t.astype('int64').to_numpy()[:,None]+np.arange(-23,1+60//n)*n*60000000000).flatten(),utc=True)
 values=a.reindex(index).to_numpy().reshape(len(t),-1,4)
 print(n,values.shape,np.isnan(values[:,:,0]).sum())
 for r,b in zip(data,values):
  r.append([[round(float(y),3) for y in x] if np.isfinite(x).all() else None for x in b])
js="""
function candles(row,n){
let bs=row[n==5?137:138],level=row[4],ts=row[3],bw=930/bs.length,edge=23+(ts%(n*60000))/(n*60000),v=bs.filter(Boolean).flat().concat(level),a=Math.min(...v),b=Math.max(...v),y=z=>219-185*(z-a)/Math.max(0.001,b-a),X=i=>84+(i+0.5)*bw,at=84+(edge+1)*bw,stamp=i=>new Date(ts-ts%(n*60000)+(i-23)*n*60000).toISOString().slice(11,16)
let g='<rect fill="#233a48" x="'+at+'" y="20" width="'+(1015-at)+'" height="207"/><text x="5" y="18">M'+n+'</text>'
for(let j=0;j<=4;j++){let z=a+(b-a)*j/4;g+='<path d="M82 '+y(z)+' H1015" stroke="#35505c"/><text x="2" y="'+(y(z)+5)+'">'+z.toFixed(2)+'</text>'}
g+='<path d="M82 '+y(level)+' H1015" stroke="#f2ca72" stroke-dasharray="6 4"/><path d="M'+at+' 18 V227" stroke="#e5f4ff" stroke-dasharray="4 3"/>'
bs.forEach((bar,i)=>{let x=X(i)
if(i%5==0)g+='<text x="'+(x-17)+'" y="248">'+stamp(i)+'</text>'
if(!bar)return
let [o,h,l,c]=bar,col=c>=o?'#54cfbc':'#fc897f'
g+='<g fill="'+col+'"><title>'+stamp(i)+' UTC　开高低收 '+bar.join(' / ')+'</title><path d="M'+x+' '+y(h)+' V'+y(l)+'" stroke="'+col+'"/><rect x="'+(x-bw*.29)+'" y="'+Math.min(y(o),y(c))+'" width="'+bw*.58+'" height="'+Math.max(1,Math.abs(y(c)-y(o)))+'"/></g>'})
$('k'+n).innerHTML=g
}
"""
html=html.replace(html.split('const data=')[1].split(',$=')[0],json.dumps(data,separators=(',',':'),allow_nan=False))
html=html.replace('p=r.slice(17)','p=r.slice(17,137)').replace("p=r.slice(17,137)","p=r.slice(17,137)").replace("for(let v of [a,0,b])","candles(r,15);candles(r,5);for(let v of [a,0,b])")
html=html.replace('<svg viewBox="0 0 1040 350"',"""<p>黄色虚线为中价关键位，白线为决策时刻。K 线取 Bid，青涨红跌。横轴标记 UTC 收盘时刻。最后 24 根完整时段及后续一小时按时钟排列，缺口留白。跨越决策时刻的 K 线包含未来报价，仅用于回看。鼠标悬停查看开高低收。</p><svg id=k15 viewBox="0 0 1040 260"></svg><svg id=k5 viewBox="0 0 1040 260"></svg><h3>可平仓浮盈 · ATR</h3><svg viewBox="0 0 1040 350" """)
html=html.replace('function draw()',js+'function draw()')
assert html.count('candles(r,15)')==1
with (R/'market.html').open('x',encoding='utf8') as f:f.write(html)
