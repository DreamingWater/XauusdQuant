"""Blind review cards. No outcome fields in the HTML."""
from .r7study import *
def chart(b,i,label):
    z=b.loc[:i,['o','h','l','c']].tail(36)
    assert z.index.max()<=i
    def y(p):return 20+150*(z.h.max()-p)/max(.001,z.h.max()-z.l.min())
    o=['<svg viewBox="0 0 600 202" width="100%">']
    for p in np.linspace(z.l.min(),z.h.max(),4):
        o.append(f'<path stroke="#e1e7eb" d="M0 {y(p)}h530"/><text x="535" y="{y(p)+4}">{p:.2f}</text>')
    for n,r in enumerate(z.itertuples()):
        if pd.isna(r.c):continue
        x=10+14.5*n
        c='#087e77' if r.c>=r.o else '#c55437'
        o.append(f'<path stroke="{c}" d="M{x} {y(r.h)}V{y(r.l)}"/><rect fill="{c}" x="{x-5}" y="{min(y(r.c),y(r.o))}" width="10" height="{max(1,abs(y(r.c)-y(r.o)))}"/>')
    return ''.join(o)+f'<text x="10" y="195">{label}　{z.index[0]:%m-%d %H:%M} 至 {z.index[-1]:%m-%d %H:%M} UTC</text></svg>'
def run():
    b,t=loadbars(5),loadbars(15)
    x=pd.read_parquet(R/'wool.parquet')
    v=x[x.book.isin(['A','B'])&(x.index.year>=2021)]
    g=v.groupby(['book',v.index.year]).sample(n=8,random_state=71).sample(frac=1,random_state=17)
    rows=[]
    for j,r in enumerate(g.itertuples()):
        side='多' if r.side==1 else '空'
        typ=f'趋势回调 · 限价 {r.limit:.3f}' if r.book=='A' else '箱体反转 · 下一报价'
        title=f'{j+1:02} / 80　{typ} · {side}　{r.Index:%Y-%m-%d %H:%M:%S} UTC　点差 {r.spread:.3f}'
        rows.append('<article><h3>'+title+'</h3>'+chart(t,r.Index,'M15')+chart(b,r.Index,'M5')+'</article>')
    g.assign(card=range(1,81))[['card','book','status','reason','bp']].to_csv(R/'review_key.csv')
    html="""<!doctype html><meta charset=utf-8><title>黄金羊毛 · 盲评</title>
<style>body{max-width:860px;margin:3% auto;padding:0 12px;background:#f2f5f7;color:#15344b;font:16px/1.6 system-ui}article{background:white;padding:12px;border-radius:12px}text{font-size:12px;fill:#425869}button,select{padding:10px;margin:5px;font-size:16px}button{background:#164b63;color:white;border:0;border-radius:6px}h3{margin:6px}</style>
<h2>黄金羊毛 · 入场盲评</h2>只显示决策前最后 36 根已有 K 线，空白表示无效，休市时间压缩。蓝绿上涨，橙红下跌。按原规则评估是否接受，暂不查看答案。选择仅在本页内存中保存，离开前导出。
<main>"""+''.join(rows)+"""</main>
<button onclick="go(-1)">上一张</button><select id="why"><option>综合判断</option><option>趋势</option><option>空间</option><option>结构</option><option>成本</option><option>时段</option><option>不明确</option></select>
<button onclick="pick(1)">接受</button><button onclick="pick(0)">放弃</button><button onclick="save()">导出 CSV</button><span id="stat"></span>
<script>
const cards=Array.from(document.querySelectorAll('article')),answers={};let n=0;
function go(step){n=Math.min(79,Math.max(0,n+step));cards.forEach((e,i)=>e.hidden=i!==n);document.getElementById('stat').textContent='已评 '+Object.keys(answers).length+' / 80　'+(answers[n]||'')}
function pick(x){answers[n]=[n+1,x,document.getElementById('why').value];go(1)}
function save(){let a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\\ufeffcard,accept,reason\\n'+Object.values(answers).join('\\n')],{type:'text/csv'}));a.download='review.csv';a.click()}
go(0)
</script>"""
    assert html.count('<article>')==80 and html.count('<svg')==160
    (R/'blind.html').write_text(html,encoding='utf8')
if __name__=='__main__':run()
