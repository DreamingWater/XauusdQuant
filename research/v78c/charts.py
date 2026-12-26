from stats import *
from PIL import Image,ImageDraw,ImageFont
L=json.loads((O/'lines.json').read_text())
fonts={n:ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n) for n in [16,18,22]}
def txt(x,y,u,n=16,color='#203954'):d.text((x,y),u,font=fonts[n],fill=color,anchor='lm')
for r in a.itertuples():
 k=r.key;line=L[str(k)]
 if not line:continue
 sub=v[v.key==k];u=sub[sub.grade=='C'].sort_values('inside',ascending=False)
 if u.empty:u=sub.sort_values('rank_dist')
 if u.empty:continue
 g=u.iloc[0];im=Image.new('RGB',(1280,570),'white');d=ImageDraw.Draw(im)
 txt(20,26,f'#{k}     {r.utc} UTC     E{r.event}  '+('多' if r.side==1 else '空')+f'     {g.grade} 级   {g.tf}     区域 {g.lo:.3f} – {g.hi:.3f}',22)
 desc=('起点已在区域内' if g.inside else f'首次触位 {g.minute:.2f} 分钟')+'   '+{'push':'先顺向','pause':'停顿','reverse':'先反向'}[g.reaction]+('   穿越后末端仍在远沿外' if g.hold else '   曾穿越' if g.cross else '   未穿越') if g.touch else '60 分钟内没有触位'
 txt(20,62,desc,18)
 txt(20,94,'蓝线  中价每 10 秒末值     黄带  选中区域     紫线  宽失效     绿线  A/B 近沿     竖线  观察起止     判定按逐笔报价',16)
 x=lambda j:100+round(1140*j/90)
 lo=min(line+[r.mid]);hi=max(line+[r.mid]);pad=(hi-lo)*.25
 lo-=pad;hi+=pad
 Y=lambda price:round(125+365*(hi-price)/(hi-lo))
 d.rectangle((100,125,1240,490),'#f2f6fa')
 if g.lo<hi and g.hi>lo:d.rectangle((100,Y(min(hi,g.hi)),1240,Y(max(lo,g.lo))),'#ffe1a1')
 for price,col in [(r.wide,'#8a4dbc'),(r.AB_target,'#007c66')]:
  if lo<price<hi:d.line((100,Y(price),1240,Y(price)),col,2)
 for j in range(5):
  price=lo+(hi-lo)*j/4;txt(10,Y(price),f'{price:.2f}')
 if g.touch:
  for j in [g.minute,g.minute+30]:d.line((x(j),125,x(j),490),'#9a5838',2)
 d.line([(100,Y(r.mid))]+[(x((j+1)/6),Y(h)) for j,h in enumerate(line)],'#154e95',2)
 for j in range(0,91,15):txt(x(j)-8,510,str(j))
 txt(20,547,f'横轴为决策后分钟    宽失效 {r.wide:.3f}   A/B 近沿 '+('覆盖' if r.AB_hit else f'{r.AB_target:.3f}')+'    超出纵轴的价位不画线')
 im.save(O/f'K{k}.png')
print(len(list(O.glob('K*.png'))))
print(w[w.key.isin(focus.key)&(w.grade=='C')][['key','inside','reaction','cross','hold']].to_string(index=False))
guard()
