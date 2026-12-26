from analysis import *
from PIL import Image,ImageDraw,ImageFont
L=json.loads((O/'series.json').read_text())
head="""<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>V7.8D 黄金净空间</title><style>body{max-width:1150px;margin:3% auto;padding:0 4%;background:#f7fafc;font:17px/1.8 'Microsoft YaHei',sans-serif;color:#193551}h2{border-top:3px solid teal;padding-top:12px}a,strong{color:#006e62}table{width:100%;border-collapse:collapse;background:white}th,td,summary{padding:6px;border-bottom:1px solid #d3dfe8}th{background:#183e55;color:white}img,svg{width:100%}summary{cursor:pointer}input{padding:12px;width:80%}</style><body>"""
fonts={i:ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',i) for i in [17,22]}
def txt(x,y,s,n=17,c='#153450'):d.text((x,y),s,font=fonts[n],fill=c,anchor='lm')
if __name__=='__main__':
 top=head+"""<h1>V7.8D　持仓路径</h1><a href="report.html">返回报告</a><p>默认展示60分钟。若缺失则展示最长可用窗口。按事件、日期、候选或盈亏搜索。蓝色为每10秒末净平仓值，红色为宽失效，绿色为移动止盈方案实际退出。退出后蓝线表示继续持有的假设路径。逐笔极值可能落在采样间隔。</p><input placeholder="输入编号、年份、候选或事件" oninput="for(let d of document.querySelectorAll('details'))d.hidden=!d.textContent.includes(this.value)">"""
 sub=r[(r.scenario=='base')&(r['mode']=='trail')].copy()
 sub['rank']=np.where(sub.H==60,200,sub.H)
 sub=sub.sort_values('rank').drop_duplicates('key',keep='last').sort_values('D')
 print(len(sub),sub[sub.focus][['key','pnl','mfe','mae','signal']].round(2))
 assert len(sub)==len(L)
 htm=[]
 for v in sub.itertuples():
  vals=L[str(v.key)][1][:v.H*6]
  st=v.side*(v.wide-v.entry)-v.cost
  hi=max(v.mfe,v.pnl,0)+.3;lo=min(-v.mae,v.pnl,st,0)-.3
  X=lambda m:round(95+1000*m/v.H)
  Y=lambda y:round(112+(hi-y)*315/(hi-lo))
  title=f'#{v.key}　{v.utc} UTC　E{v.event} '+('多' if v.side==1 else '空')+f'　{v.H}分钟　'+('候选 ' if v.focus else '')+('盈利' if v.pnl>0 else '非盈利')+f' {v.pnl:+.2f}'
  info=f'逐笔最高 {v.mfe:+.2f}   最低 {-v.mae:+.2f}   触发 {v.signal:.2f} 分钟   成交 {v.exitms/M:.2f} 分钟   入场 {v.entry:.3f}   退出 {v.exit:.3f}  失效 {v.wide:.3f}'
  dots=[(X((j+1)/6),Y(p)) for j,p in enumerate(vals)]
  htm.append(f'<details><summary>{title}</summary>{info}<svg viewBox="0 0 1130 480"><rect width="1130" height="480" fill="white"/>')
  im=Image.new('RGB',(1130,480),'white') if v.focus else None
  if im:
   d=ImageDraw.Draw(im);txt(20,24,title,22);txt(20,57,info);txt(20,85,'美元/盎司    蓝线  继续持有净值     红线  宽失效     绿点  实际退出     横轴  分钟')
  for val,col in [(0,'#89959f'),(st,'#c35448'),(hi,'#e6eaf0'),(lo,'#e6eaf0')]:
   if val==st and abs(Y(st)-Y(0))<21:continue
   if val in (hi,lo) and min(abs(Y(val)-Y(st)),abs(Y(val)-Y(0)))<21:continue
   y=Y(val)
   htm.append(f'<path d="M95 {y}h1000" stroke="{col}"/><text x="5" y="{y}">{val:.2f}</text>')
   if im:d.line((95,y,1095,y),col,2);txt(5,y,f'{val:.2f}')
  for j in range(5):
   m=v.H*j/4;htm.append(f'<text x="{X(m)}" y="460">{m:g}</text>')
   if im:txt(X(m),458,f'{m:g}')
  x=X(v.exitms/M);y=Y(v.pnl)
  htm.append('<polyline stroke="#1859a0" fill="none" stroke-width="2" points="'+' '.join(f'{i},{j}' for i,j in dots)+f'"/><circle cx="{x}" cy="{y}" r="7" fill="#008260"/></svg></details>')
  if im:
   d.line(dots,'#1859a0',2);d.ellipse((x-6,y-6,x+6,y+6),'#008260');im.save(O/f'K{v.key}.png')
 (O/'atlas.html').write_text(top+''.join(htm)+'</body></html>',encoding='utf8')
 ac=pd.read_csv(O/'account.csv')
 im=Image.new('RGB',(1150,560),'white');d=ImageDraw.Draw(im)
 txt(22,24,'60 分钟移动止盈   |   单仓已平仓余额   ·   初始 100,000 美元',22)
 txt(22,59,'蓝色  扩展主情景     红色  扩展压力     绿色  原候选主情景     橙色  原候选压力（两条接近重叠）')
 xx=lambda t:100+int((t-1451606400000)/(1767225600000-1451606400000)*1000)
 yy=lambda v:round(490-v/105000*396)
 for val in range(0,100001,20000):txt(9,yy(val),f'{val:,}');d.line((100,yy(val),1100,yy(val)),'#dce4ea')
 for year in range(2016,2026):txt(xx(pd.Timestamp(str(year)).value//1000000),520,str(year))
 for q,col in zip([('base',False),('stress',False),('base',True),('stress',True)],['#1766ae','#d04b44','#018071','#ec9232']):
  g=ac[(ac.scenario==q[0])&(ac.focus==q[1])&(ac['mode']=='trail')]
  pts=[(100,yy(100000))]
  for v in g.itertuples():pts.extend([(xx(v.exitUTCms),pts[-1][1]),(xx(v.exitUTCms),yy(v.balance))])
  d.line(pts+[(1100,pts[-1][1])],col,3 if q[0]=='base' else 2)
 im.save(O/'balance.png');guard()
