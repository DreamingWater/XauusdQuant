from evaluate import *
guard()
a=pd.read_parquet(R/'trades.parquet')
a['status']=np.select([a.intime.isna(),a.net.isna()],['cancel','late'],'normal')
a['extended']=a.net
a['wait']=np.nan
a['month']=a.index.strftime('%Y-%m')
a=a.reset_index()
for i,(m,w) in enumerate(a[a.status=='late'].groupby('month')):
    if i%8==0:guard()
    p=pq.ParquetFile(ROOT/f'ticks/development/{m}.parquet')
    targets=(w.time.astype('int64')//1000000+np.where(w.book.isin(['S','L']),60000,7200000))
    for j in range(p.num_row_groups):
        stat=p.metadata.row_group(j).column(0).statistics
        todo=targets[targets< pd.Timestamp(stat.max).value//1000000] if stat else targets
        if todo.empty:continue
        x=p.read_row_group(j,columns=['timestamp','bid','ask'],use_threads=False).to_pandas()
        if m=='2021-03':
            add=pd.read_parquet(ROOT/'r3_run/recovered.parquet')
            add['timestamp']=pd.to_datetime(add.time,unit='ms',utc=True)
            x=pd.concat([x,add[['timestamp','bid','ask']]]).sort_values('timestamp')
        for k,d in todo.items():
            loc=x.timestamp.searchsorted(pd.Timestamp(d,unit='ms',tz='UTC'),side='right')
            if loc>=len(x):continue
            exit=x.iloc[loc];wait=exit.timestamp.value//1000000-d
            assert wait>10000
            a.at[k,'wait']=wait/1000
            v=a.loc[k]
            if exit.timestamp.date()==v.time.date():
                pnl=exit.bid-v.ina if v.sign>0 else v.inb-exit.ask
                a.at[k,'extended']=pnl*20000/(v.ina+v.inb)-3
            targets=targets.drop(k)
        del x
        time.sleep(.15)
        if targets.empty:break
a[a.status!='normal'].to_csv(R/'late.csv',index=False)
d=a.groupby('book').agg(canceled=('status',lambda x:(x=='cancel').sum()),late=('status',lambda x:(x=='late').sum()),wait=('wait','max'),filled=('extended','count'),net=('extended','mean'))
d['still']=a.groupby('book').size()-d.filled-d.canceled
d.to_csv(R/'extended.csv')
print(d)
guard()
