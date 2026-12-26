from study import *
import json
from PIL import Image,ImageDraw,ImageFont
head="""<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>V7.8G 黄金市场结构</title><style>body{max-width:1140px;margin:3% auto;padding:0 4%;background:#f6f9fc;font:17px/1.85 'Microsoft YaHei',sans-serif;color:#1b3852}h2{border-top:3px solid teal;padding-top:12px}a,strong{color:#00665e}table{width:100%;border-collapse:collapse;background:white}th,td{padding:6px;border-bottom:1px solid #d3dfe8}th{background:#183e55;color:white}img,canvas{width:100%}select,button,input{padding:10px;margin:4px}</style><body>"""
def make():
 frame=bars();T=frame.index.asi8//1000000;V=frame[['open','high','low','close']].values
 pairs=pd.read_csv(O/'pairs.csv').sort_values(['distance'])
 by=b.set_index('D')
 names={'up':'上行','down':'下行','range':'震荡'}
 def series(t):
  j=T.searchsorted(t)
  assert T[j]==t and T[j+6]-T[j-24]==9000000
  r=by.loc[t]
  return [r.utc,names[r.state],((V[j-24:j+7]-r.mid)/r.atr).round(3).tolist()]
 allrows={str(t):series(t) for t in set(pairs.positive)|set(pairs.negative)}
 info=[[str(r.positive),str(r.negative),names[r.kind],r.year,round(r.distance,3)] for r in pairs.itertuples()]
 html=head+"""<h1>黄金 M5 · 相似结构对照</h1><a href="report.html">返回报告</a><p>按匹配距离由近至远排列。蓝底为已知行情，黄底为随后30分钟。纵轴是相对决策收盘价的 ATR 倍数，两图共用刻度。可先隐藏右侧行情复核，配对本身已使用结果标签。</p>
<select id="kind"><option>全部</option><option>上行</option><option>下行</option><option>震荡</option></select><select id="yr"><option>全部年份</option></select>
<button onclick="go(-1)">上一组</button><button onclick="go(1)">下一组</button><label><input type="checkbox" id="hide">隐藏未来</label><div id="msg"></div><canvas id="cv" width="1120" height="760"></canvas>
<script>const data=DATA,rows=ROWS;const el=id=>document.getElementById(id);let list=rows,i=0;for(let y=2016;y<=2025;y++)el('yr').add(new Option(y,y));for(let id of ['kind','yr'])el(id).onchange=()=>{list=rows.filter(x=>(!el('kind').selectedIndex||x[2]==el('kind').value)&&(!el('yr').selectedIndex||x[3]==el('yr').value));i=0;go(0)};el('hide').onchange=()=>go(0);
function go(d){const p=el('cv').getContext('2d');p.fillStyle='white';p.fillRect(0,0,1120,760);if(!list.length){el('msg').innerText='该筛选没有记录';return}i=(i+d+list.length)%list.length;const r=list[i],blind=el('hide').checked;el('msg').innerText=(i+1)+' / '+list.length+'   匹配距离 '+r[4];let ar=[data[r[0]],data[r[1]]],lim=Math.max(3,...ar.flatMap(a=>a[2].slice(0,blind?25:31).flat().map(Math.abs)));ar.forEach(([time,name,v],j)=>{let top=380*j;const Y=y=>top+195-142*y/lim;p.font='19px sans-serif';p.fillStyle='#193552';p.fillText(time+' UTC    '+(blind?'':name),55,top+25);p.fillStyle='#ebf5fb';p.fillRect(52,top+40,825,310);p.fillStyle='#fff1d9';p.fillRect(877,top+40,198,310);p.fillStyle='#254068';for(let k of [-3,0,3]){p.fillText(k,13,Y(k));p.fillRect(52,Y(k),1023,1)}v.slice(0,blind?25:31).forEach(([o,h,l,c],k)=>{let x=68+33*k;p.fillStyle=c>=o?'#008578':'#c04b42';p.fillRect(x,Y(h),2,Y(l)-Y(h)+1);p.fillRect(x-10,Y(Math.max(o,c)),21,Math.abs(Y(o)-Y(c))+1);if(k%6==0){p.fillStyle='#193552';p.fillText((k-24)*5,x-12,top+373)}})})}go(0)</script></body></html>"""
 (O/'atlas.html').write_text(html.replace('DATA',json.dumps(allrows,ensure_ascii=False,separators=(',',':'))).replace('ROWS',json.dumps(info,ensure_ascii=False)),encoding='utf8')
 font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
 for kind,y in [('up',2021),('down',2022),('range',2023)]:
  r=pairs[(pairs.kind==kind)&(pairs.year==y)].iloc[0]
  im=Image.new('RGB',(1140,750),'white');pen=ImageDraw.Draw(im)
  ar=[allrows[str(t)] for t in [r.positive,r.negative]]
  lim=max(3,max(abs(np.array(a[2])).max() for a in ar))
  for j,(time,label,v) in enumerate(ar):
   top=j*375;Y=lambda y:int(top+190-140*y/lim)
   pen.text((30,top+4),f'{time} UTC    {label}    |    M5    蓝底  决策前    黄底  随后30分钟    纵轴 ATR    横轴 分钟',font=font,fill='#193552')
   pen.rectangle((52,top+40,877,top+345),'#ebf5fb');pen.rectangle((877,top+40,1075,top+345),'#fff1d9')
   for h in [-3,0,3]:
    pen.text((10,Y(h)),str(h),anchor='lm',font=font,fill='#193552');pen.line((52,Y(h),1075,Y(h)),'#99abba')
   for k,(o,h,l,c) in enumerate(v):
    x=68+k*33;col='#008578' if c>=o else '#c04b42'
    pen.line((x,Y(h),x,Y(l)),col,2);pen.rectangle((x-10,Y(max(o,c)),x+10,Y(min(o,c))),col)
    if k%6==0:pen.text((x-15,top+346),str((k-24)*5),font=font,fill='#193552')
  im.save(O/(kind+'.png'))
 guard()
if __name__=='__main__':make()
