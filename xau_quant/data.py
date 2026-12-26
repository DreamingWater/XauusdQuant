"""Read-only market data catalog. Holdout has no research loader."""
from pathlib import Path
import hashlib
import pandas as pd
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
TRAIN = 'train_2016_2025'
FINAL = 'final_test_2026'
START = pd.Timestamp('2016-01-01', tz='UTC')
CUT = pd.Timestamp('2026-01-01', tz='UTC')

def require(ok, message):
    if not ok:
        raise ValueError(message)

def development(index):
    if not isinstance(index, pd.DatetimeIndex) or str(index.tz) != 'UTC':
        raise ValueError('UTC index required')
    if index.hasnans or not index.is_monotonic_increasing or not len(index):
        raise ValueError('Invalid time sequence')
    if index[0] < START or index[-1] >= CUT:
        raise PermissionError('Outside development period. Final test is sealed.')

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

class Catalog:
    def __init__(self, root=ROOT):
        self.root = Path(root).resolve()

    @property
    def summary(self):
        return pd.read_csv(self.root/'bars_checked/summary.csv')

    def _manifest(self, split):
        require(split in (TRAIN, FINAL), 'Unknown split')
        df = pd.read_csv(self.root/'R1_QA'/f'{split}.csv')
        if split == TRAIN:
            expected = [str(x)+'.parquet' for x in pd.period_range('2016-01','2025-12',freq='M')]
            require([Path(p).name for p in df.file] == expected, 'Monthly order')
        return df

    def _path(self, row, split):
        path = Path(row.file).resolve()
        groups = ['ticks/development'] if split==TRAIN else ['ticks/holdout_2026','R1_QA/extension_ms']
        require(path.parent in [self.root/g for g in groups], 'Split path mismatch')
        require(digest(path)==row.sha256, f'Changed input {path}')
        return path

    def _bar(self, split, n):
        require(n in (1,5,15), 'Unknown timeframe')
        item, = self.summary[(self.summary.split==split)&(self.summary.minutes==n)].itertuples()
        path = self.root/'bars_checked'/split/f'M{n}.parquet'
        require(digest(path)==item.sha256, 'Bar checksum')
        return path,item

    def audit(self):
        # No holdout features, trading decisions, predictions or labels.
        result={}
        for split in (TRAIN,):
            manifest=self._manifest(split)
            lo,hi=(START,CUT) if split==TRAIN else (CUT,pd.Timestamp('2027-01-01',tz='UTC'))
            last=lo-pd.Timedelta('1ms')
            for row in manifest.itertuples():
                f=pq.ParquetFile(self._path(row,split))
                require(f.metadata.num_rows==row.rows and str(f.schema_arrow.field('timestamp').type)=='timestamp[ms, tz=UTC]', 'Tick schema')
                col=f.schema_arrow.names.index('timestamp')
                first=pd.Timestamp(row.first_utc)
                for i in range(f.num_row_groups):
                    stats=f.metadata.row_group(i).column(col).statistics
                    a,b=pd.Timestamp(stats.min),pd.Timestamp(stats.max)
                    require(not stats.null_count and lo<=a<=b<hi and (last<a if i==0 else last<=a),'Tick boundary')
                    if i==0: require(a==first,'Start mismatch')
                    last=b
                require(last==pd.Timestamp(row.last_utc),'End mismatch')
            rows={}
            for n in (1,5,15):
                path,item=self._bar(split,n)
                z=pd.read_parquet(path,columns=['ticks','available_utc','timestamp'])
                require(z.index.is_unique and z.index.is_monotonic_increasing and lo<=z.index.min() and z.index.max()<hi,'Bar boundary')
                require((z.index.floor(f'{n}min')==z.index).all() and (z.available_utc==z.index+pd.Timedelta(minutes=n)).all(),'Bar availability')
                require(len(z)==item.rows and z.ticks.sum()==manifest.rows.sum()==item.ticks,'Counts')
                rows[f'M{n}']=len(z)
            result[split]=dict(files=len(manifest),ticks=int(manifest.rows.sum()),last=str(last),**rows)
        return result

    def ticks(self, month):
        if str(month)[:4]=='2026': raise PermissionError('Final test is sealed')
        row, = (r for r in self._manifest(TRAIN).itertuples() if Path(r.file).stem==month)
        df=pd.read_parquet(self._path(row,TRAIN),columns=['timestamp','bid','ask','source']).set_index('timestamp')
        development(df.index)
        require(len(df)==row.rows and df.source.between(0,4).all() and (df.ask>=df.bid).all() and (df.bid>0).all(), 'Invalid ticks')
        df['bid']=df.bid/1000.0
        df['ask']=df.ask/1000.0
        return df

    def bars(self, n, start, end):
        start,end=pd.Timestamp(start),pd.Timestamp(end)
        if not START<=start<end<=CUT: raise PermissionError('Development only')
        df=pd.read_parquet(self._bar(TRAIN,n)[0],filters=[('timestamp','>=',start),('timestamp','<',end)])
        development(df.index)
        return df[df.available_utc< CUT]

