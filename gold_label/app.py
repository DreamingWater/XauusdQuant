from pathlib import Path
import tkinter as tk
from tkinter import messagebox
import pandas as pd,numpy as np,sqlite3,sys,time
R=Path(__file__).resolve().parent
smoke='--test' in sys.argv
root=tk.Tk()
root.tk.call('tk','scaling',1.25)
root.title('金图  ·  XAUUSD 行情回放与标注')
root.geometry('1320x820');root.minsize(1090,660)
if smoke:root.withdraw()
else:root.state('zoomed')
bg='#0a111b';panel='#111e2c';muted='#91a8bd';fg='#e7eef5';gold='#f4c671';grid='#203144'
colors={'上升':'#ff8978','下降':'#4bd5ae','震荡':'#eaba61','不确定':'#ac9ce8','做多':'#ff8978','做空':'#4bd5ae','观望':'#75bcff'}
modes=['浏览']+list(colors)
units=['日线','月线','15分钟','5分钟']
root.configure(bg=bg)
def label(p,s,c=fg,size=10):
    a=tk.Label(p,text=s,fg=c,bg=p['bg'],font=('Microsoft YaHei UI',size),padx=5)
    a.pack(side='left');return a
def bar():
    a=tk.Frame(root,bg=bg);a.pack(fill='x',padx=10,pady=4);return a
def btn(p,s,fn,c=fg):
    a=tk.Button(p,text=s,command=fn,font=('Microsoft YaHei UI',10),bg=grid,fg=c,activebackground=gold,activeforeground=bg,relief='flat',bd=0,padx=9,pady=4,cursor='hand2')
    a.pack(side='left',padx=2);return a
top=bar()
label(top,'◆  金图   XAUUSD',gold,14)
label(top,'北京时间',muted)
date=tk.Entry(top,width=17,bg=panel,fg=fg,insertbackground=fg,font=('Consolas',12),relief='flat')
date.pack(side='left',ipady=5)
btn(top,'定位',lambda:jump(),gold)
for n,t in [(-12,'−1时'),(-1,'‹ 前一根'),(1,'后一根 ›'),(12,'+1时')]:btn(top,t,lambda n=n:move(cur+n))
btn(top,'标注记录',lambda:records())
btn(top,'导出 CSV',lambda:export())
status=label(top,'加载行情…',gold)
tools=bar();buttons=[]
for i,t in enumerate(modes):buttons.append(btn(tools,t,lambda i=i:mode(i),colors.get(t,fg)))
label(tools,'备注',muted)
note=tk.Entry(tools,width=18,bg=panel,fg=fg,insertbackground=fg,relief='flat')
note.pack(side='left',ipady=5)
btn(tools,'撤销末条',lambda:undo())
btn(tools,'标当前点',lambda:point())
hint=label(bar(),'正在读取开发集，请稍候',muted)
body=tk.Frame(root,bg=bg);body.pack(fill='both',expand=True,padx=8)
for i in range(3):body.rowconfigure(i,weight=[9,10,11][i],uniform='r')
for i in range(2):body.columnconfigure(i,weight=1,uniform='c')
can=[]
for i in range(4):
    a=tk.Canvas(body,bg=panel,highlightthickness=0,cursor='crosshair')
    a.grid(row=max(0,i-1),column=i if i<2 else 0,columnspan=1 if i<2 else 2,sticky='nsew',padx=3,pady=3)
    can.append(a)
foot=bar()
label(foot,'2016',muted)
slider=tk.Scale(foot,orient='horizontal',showvalue=False,bg=bg,troughcolor=grid,activebackground=gold,highlightthickness=0,bd=0,sliderlength=25,width=14)
slider.pack(side='left',fill='x',expand=True)
label(foot,'2025   ·   Bid   红涨绿跌',muted)
root.update()
db=sqlite3.connect(':memory:' if smoke else R/'人工标注.sqlite3')
db.row_factory=sqlite3.Row
db.execute("""create table if not exists tags(id integer primary key,symbol text,kind text,label text,period text,start_utc text,end_utc text,seen_until_utc text,latest_seen_session_utc text,source text,note text,created_utc text,deleted integer default 0)""")
d=pd.read_parquet(R.parent/'bars_checked/train_2016_2025/M5.parquet',columns=['bid_open','bid_high','bid_low','bid_close','full_minutes','available_utc'])
ix=d.index;ends=d.available_utc.array
assert ix.is_unique and ix.is_monotonic_increasing and ix.year.min()==2016 and ix.year.max()==2025
assert (ends==ix+pd.Timedelta(minutes=5)).all()
x=d.iloc[:,:4].to_numpy();bad=np.cumsum(np.r_[0,~d.full_minutes.values])
day=(ix.tz_convert('America/New_York').tz_localize(None)+pd.Timedelta(hours=6)).normalize()
groups=[]
def agg(a):
    return [a[0,0],a[:,1].max(),a[:,2].min(),a[-1,3]]
for key in [day,day.to_period('M'),ix.floor('15min'),ix]:
    starts=np.flatnonzero(~key.duplicated())
    assert key.is_monotonic_increasing
    v=np.column_stack([x[starts,0],np.maximum.reduceat(x[:,1],starts),np.minimum.reduceat(x[:,2],starts),x[np.r_[starts[1:],len(x)]-1,3]])
    groups.append((starts,v))
def fmt(t):return t.tz_convert('Asia/Shanghai').strftime('%Y-%m-%d %H:%M')
def stamp(i):return ends[i].isoformat()
def find(s):return int(ends.searchsorted(pd.Timestamp(s),side='right'))-1
cur=find('2023-06-15 15:00+08:00');peak=cur
count=[64,48,126,150];layouts={};sel=0;drag=None;pending=None
def refresh():
    global tags
    tags=[(dict(r),int(ix.searchsorted(pd.Timestamp(r['start_utc']))),find(r['end_utc'])) for r in db.execute('select * from tags where deleted=0 order by id')]
    status.config(text=f'已存 {len(tags)} 条')
def window(k,last):
    starts,v=groups[k];j=starts.searchsorted(last,'right')
    a=max(0,j-count[k]);s=starts[a:j];e=np.r_[s[1:]-1,last]
    q=v[a:j].copy();q[-1]=agg(x[s[-1]:last+1])
    return s,e,q
def draw():
    global pending
    pending=None
    for k,c in enumerate(can):
        c.delete('all')
        W=c.winfo_width();H=c.winfo_height()
        if W<100:continue
        s,e,q=window(k,cur)
        l=q[:,2].min();h=q[:,1].max();pad=max((h-l)*.09,.1);l-=pad;h+=pad
        w=W-84;step=w/len(s);bottom=H-23
        Y=lambda p:30+(h-p)/(h-l)*(bottom-30)
        X=lambda i:9+(i+.5)*step
        layouts[k]=(s,e,q,step,X(0),w,bottom)
        def txt(a,b,t,col=muted,size=9,anchor='w'):
            c.create_text(a,b,text=t,fill=col,font=('Microsoft YaHei UI',size),anchor=anchor)
        txt(10,15,units[k],gold,11)
        for p in np.linspace(l,h,5):
            c.create_line(8,Y(p),w+9,Y(p),fill=grid)
            txt(w+13,Y(p),f'{p:.2f}')
        for i in np.unique(np.linspace(0,len(s)-1,max(2,w//128)).astype(int)):
            c.create_line(X(i),30,X(i),bottom,fill=grid)
            t=day[s[i]].strftime('%Y-%m' if k==1 else '%m-%d') if k<2 else fmt(ends[e[i]])[5:]
            txt(min(w-36,max(47,X(i))),H-11,t,anchor='center')
        for r,a,b in tags:
            if b>cur or b<s[0] or a>cur:continue
            u=s.searchsorted(a,'right')-1;j=s.searchsorted(b,'right')-1
            col=colors[r['label']]
            if r['kind']=='区间':
                if r['period']!=units[k]:continue
                left=X(max(0,u))-step/2
                c.create_rectangle(left,30,X(j)+step/2,bottom,fill=col,stipple='gray12',outline=col)
                txt(left+2,39,r['label'],col)
            else:
                if k<2 and r['period']!=units[k]:continue
                txt(X(j),bottom-9,r['label'],col,9,'center')
        for i,(o,hi,lo,cl) in enumerate(q):
            color='#fa746c' if cl>=o else '#28ccaa'
            a=X(i);b=min(step*.32,9)
            c.create_line(a,Y(hi),a,Y(lo),fill=color)
            c.create_rectangle(a-b,min(Y(o),Y(cl)),a+b,max(Y(o),Y(cl))+1,fill=color,outline='')
            if bad[e[i]+1]>bad[s[i]] or (k>=2 and (e[i]-s[i]+1<([0,0,3,1][k]) or (i and ix[s[i]]!=ends[e[i-1]]))):
                txt(a,33,'·',gold,12,'center')
        y=Y(q[-1,3])
        c.create_line(9,y,w+9,y,fill='#678398',dash=(3,5))
        c.create_rectangle(w+9,y-9,W,y+9,fill=gold,outline='')
        txt(w+12,y,f'{q[-1,3]:.2f}',bg)
        c.create_text(86,15,anchor='w',fill=fg,font=('Consolas',10),tags='info')
        info(k,len(s)-1)
def info(k,j):
    s,e,q,*_=layouts[k]
    o,h,l,b=q[j]
    can[k].itemconfig('info',text=f'{fmt(ends[e[j]])}   O {o:.2f}  H {h:.2f}  L {l:.2f}  C {b:.2f}')
def redraw(*_):
    global pending
    if pending is None:pending=root.after(20,draw)
def move(i):
    global cur,peak
    cur=max(0,min(len(ix)-1,int(i)));peak=max(peak,cur)
    date.delete(0,'end');date.insert(0,fmt(ends[cur]))
    slider.set(cur);redraw()
def jump(*_):
    try:t=pd.Timestamp(date.get()).tz_localize('Asia/Shanghai')
    except Exception:return messagebox.showerror('时间格式','请输入北京时间，例如 2023-06-15 15:00')
    if pd.isna(t) or not ends[0]<=t<=ends[-1]:return messagebox.showwarning('超出开发集','请选择 2016 至 2025 年内的有效时间')
    move(ends.searchsorted(t,'right')-1)
def mode(i):
    global sel
    sel=i
    for j,b in enumerate(buttons):b.configure(bg=gold if j==i else grid,fg=bg if j==i else colors.get(modes[j],fg))
    hint.config(text=['拖动任一图联动回放 · 滚轮缩放 · 方向键步进 · 黄点提示不完整或断档 · 日/月按纽约交易日，右端仅聚合已知行情','在目标周期按住左键拖出区间，松开保存 · 首尾均含所选K线 · Esc 返回浏览','点击对应K线按可见收盘时刻记录，或点“标当前点” · Esc 返回浏览'][0 if i==0 else 1 if i<5 else 2])
def save(k,a,b):
    name=modes[sel];kind='区间' if sel<5 else '时点'
    if kind=='时点':a=b
    for r,u,v in tags:
        if r['kind']==kind and (r['period']==units[k] if kind=='区间' else True) and max(a,u)<=min(b,v):
            return messagebox.showwarning('已有标注','同周期趋势区间不能重叠，同一时刻只保留一个决定。请在标注记录中检查。')
    start=ix[a].isoformat() if kind=='区间' else stamp(b)
    with db:db.execute('insert into tags(symbol,kind,label,period,start_utc,end_utc,seen_until_utc,latest_seen_session_utc,source,note,created_utc) values(?,?,?,?,?,?,?,?,?,?,?)',('XAUUSD',kind,name,units[k],start,stamp(b),stamp(cur),stamp(peak),'人工',note.get(),pd.Timestamp.now(tz='UTC').isoformat()))
    note.delete(0,'end');refresh();mode(0);redraw()
    hint.config(text=f'已保存  {units[k]}  {name}  '+(fmt(ix[a])+' 至 ' if kind=='区间' else '')+fmt(ends[b])+'    ·    已返回浏览')
def point():
    if sel<5:return hint.config(text='请先选择 做多 / 做空 / 观望，再点标当前点。')
    save(3,cur,cur)
def remove(i):
    with db:db.execute('update tags set deleted=1 where id=?',(i,))
    refresh();redraw()
def undo():
    if tags and messagebox.askyesno('撤销',f"撤销最后一条 {tags[-1][0]['label']} 标注？"):remove(tags[-1][0]['id'])
def records():
    win=tk.Toplevel(root);win.title('人工标注 · 双击定位');win.configure(bg=bg)
    box=tk.Listbox(win,font=('Microsoft YaHei UI',11),bg=panel,fg=fg,width=92,height=16,selectbackground='#296084',selectforeground=fg)
    box.pack(fill='both',expand=True)
    items=tags[::-1]
    for r,a,b in items:box.insert('end',f"  #{r['id']}   {r['period']}  {r['label']}    {fmt(pd.Timestamp(r['start_utc']))} → {fmt(ends[b])}    {r['note']}")
    def pick(delrow=False):
        if not box.curselection():return
        r,a,b=items[box.curselection()[0]]
        if delrow:
            if not messagebox.askyesno('删除','确认移除此标签？',parent=win):return
            remove(r['id'])
        else:move(b);mode(0)
        win.destroy()
    box.bind('<Double-1>',lambda e:pick())
    btn(win,'定位到终点',pick);btn(win,'移除选中',lambda:pick(True))
def export():
    path=R/('标注_'+str(time.time_ns())+'.csv')
    df=pd.read_sql_query('select * from tags where deleted=0 order by start_utc',db)
    df.to_csv(path,encoding='utf-8-sig',index=False)
    messagebox.showinfo('已导出',str(path))
def index(k,x):
    s,e,q,step,*_=layouts[k]
    return min(len(s)-1,max(0,int((x-9)//step)))
def press(k,x):
    global drag,pending
    if pending is not None:root.after_cancel(pending);pending=None;draw()
    s,e,q,step,*_=layouts[k]
    drag=(k,x,index(k,x),step,groups[k][0].searchsorted(cur,'right')-1,cur)
def motion(k,x):
    if not drag:return
    _,origin,j,step,base,start=drag
    if sel==0:
        shift=round((origin-x)/step);u=groups[k][0]
        t=max(0,min(len(u)-1,base+shift))
        move(start if not shift else u[t+1]-1 if t+1<len(u) else len(ix)-1)
    elif sel<5:
        c=can[k];c.delete('select')
        c.create_rectangle(origin,30,x,c.winfo_height()-23,outline=gold,width=2,tags='select')
def release(k,x):
    global drag
    if not drag:return
    _,_,j,_,_,_=drag
    drag=None;can[k].delete('select')
    if sel:
        i=index(k,x);s,e=layouts[k][:2]
        save(k,s[min(i,j)],e[max(i,j)] if sel<5 else e[i])
def hover(k,x):
    if drag or k not in layouts:return
    t=layouts[k][1][index(k,x)]
    for j,c in enumerate(can):
        s,e,q,step,x0,w,h=layouts[j];c.delete('cross')
        i=s.searchsorted(t,'right')-1
        if i>=0:
            a=x0+i*step
            c.create_line(a,30,a,h,dash=(3,3),fill=gold,tags='cross')
            info(j,i)
def clear():
    for j,c in enumerate(can):
        c.delete('cross')
        if j in layouts:info(j,-1)
def zoom(k,delta):
    count[k]=min(260,max(12,int(count[k]*(.8 if delta>0 else 1.25))))
    redraw()
for k,c in enumerate(can):
    c.bind('<Configure>',redraw)
    c.bind('<ButtonPress-1>',lambda e,k=k:press(k,e.x))
    c.bind('<B1-Motion>',lambda e,k=k:motion(k,e.x))
    c.bind('<ButtonRelease-1>',lambda e,k=k:release(k,e.x))
    c.bind('<Motion>',lambda e,k=k:hover(k,e.x))
    c.bind('<Leave>',lambda e:clear())
    c.bind('<MouseWheel>',lambda e,k=k:zoom(k,e.delta))
date.bind('<Return>',jump)
root.bind('<Escape>',lambda e:mode(0))
for key,n in [('Left',-1),('Right',1)]:root.bind('<'+key+'>',lambda e,n=n:None if isinstance(e.widget,tk.Entry) else move(cur+n))
slider.configure(from_=0,to=len(ix)-1,command=lambda n:move(int(n)) if int(n)!=cur else None)
refresh();mode(0);move(cur)
if smoke:
    root.deiconify();root.update();draw();print(top.winfo_reqwidth(),tools.winfo_reqwidth())
    for k in range(4):
        assert layouts[k][1][-1]==cur
        s,e,q=window(k,cur)
        assert np.array_equal(q[-1],agg(x[s[-1]:cur+1]))
    old=cur;press(2,300);motion(2,400);release(2,400);assert cur<old
    draw();mode(1);press(3,240);release(3,380);mode(5);point()
    assert len(tags)==2 and tags[-1][2]==cur
    remove(tags[-1][0]['id']);assert len(tags)==1
    import io
    buff=io.StringIO()
    original=pd.DataFrame.to_csv
    pd.DataFrame.to_csv=lambda df,path,**kw:original(df,buff,index=False)
    messagebox.showinfo=lambda *args:None
    export();buff.seek(0);assert pd.read_csv(buff).label.tolist()==['上升']
    print('OK',len(d),date.get(),len(layouts))
    root.destroy()
else:root.mainloop()

