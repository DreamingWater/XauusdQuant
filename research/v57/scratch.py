from pathlib import Path
s=Path(__file__).with_name('train.py').read_text(encoding='utf-8-sig')
s=s[:s.index(' model.load_state_dict(t.load(R/(name+\'_pre') ]
s=s.replace("zip('ABCDEFGH'","zip('S'").replace("np.savez(R/'truth.npz',ts=D[te].asi8,y=y[te],w=w[te],year=D.year.values[te])","assert np.array_equal(np.load(R/'truth.npz')['y'],y[te])").replace('  for h in t.tensor(ids','  if ep<2:continue\n  for h in t.tensor(ids')
exec(s)
guard()
