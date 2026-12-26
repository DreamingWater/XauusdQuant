from pathlib import Path
import pandas as pd, json,sys
from PIL import Image,ImageFont,ImageDraw
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent/'v77g'))
from current_guard import guard
guard()
a=pd.read_csv(O/'audit.csv');z=pd.read_csv(O/'levels.csv')
bars=json.loads((O/'bars.json').read_text())
fonts={i:ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',i) for i in [16,18,22]}
def txt(x,y,m,n=16,col='#193755'):d.text((x,y),m,font=fonts[n],fill=col,anchor='lm')
def fmt(x):return '—' if pd.isna(x) else f'{x:.3f}'
for i,r in enumerate(a.itertuples()):
 if i%80==0:guard()
 im=Image.new('RGB',(1440,1150),'white');d=ImageDraw.Draw(im)
 txt(25,24,f'V7.8B    #{r.key}     {r.utc} UTC     E{r.event}   '+('多' if r.side==1 else '空')+f'     分级宽风险比  {fmt(r.AB_wide)}     '+('A/B 覆盖入场' if r.AB_hit else ('C 覆盖入场' if r.weak else '入场未被覆盖')),22)
 txt(25,61,f'蓝  入场 {fmt(r.entry_ref)}      紫  回踩 {fmt(r.invalid_ref)}      红  宽失效 {fmt(r.wide)}      深灰  摆动扩展 {fmt(r.deep)}      绿  A/B 近沿 {fmt(r.AB_target)}',18)
 txt(25,94,'背景按原始区域显示    A 金色   B 淡黄   C 灰蓝     ｜   各周期最多 72 根已收盘线，独立纵轴，远端价位超出视窗时仅在上方列值')
 t=z[z.key==r.key]
 for j,(tf,v) in enumerate(bars[str(r.key)].items()):
  y=122+j*204;low=min(q[2] for q in v);high=max(q[1] for q in v);pad=(high-low)*.08
  low-=pad;high+=pad
  def Y(x):return round(y+178*(high-x)/(high-low))
  d.rectangle((120,y,1420,y+178),'#f4f7fa')
  txt(10,y+88,tf+"  "+str(len(v)))
  for price in [low,high]:txt(35,Y(price),f'{price:.2f}')
  for l in t[t.tf==tf].sort_values('grade',ascending=False).itertuples():
   if l.hi>=low and l.lo<=high:d.rectangle((120,Y(min(high,l.hi)),1420,Y(max(low,l.lo))),{'A':'#ffcd78','B':'#fff0bc','C':'#d8e1ef'}[l.grade])
  for ix,(o,h,l,c) in enumerate(v):
   x=129+ix*18;col='#067d77' if c>=o else '#bd4a3b'
   d.line((x,Y(h),x,Y(l)),col,2);d.rectangle((x-5,Y(max(o,c)),x+5,Y(min(o,c))),col)
  for p,color in [(r.deep,'#344055'),(r.invalid_ref,'#8c30b8'),(r.wide,'#d32944'),(r.entry_ref,'#2453ed'),(r.AB_target,'#008452')]:
   if low<=p<=high:
    for x in range(120,1410,14):d.line((x,Y(p),x+8,Y(p)),color,2)
 im.save(O/f'K{r.key}.png',compress_level=2)
guard()
