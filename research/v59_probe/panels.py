import pandas as pd,numpy as np
from PIL import Image,ImageDraw
from pathlib import Path
R=Path(__file__).resolve().parent
g=pd.read_csv(R.parent/'v59/pred.csv');d=np.load(R.parent/'v59/data.npz')
for k,w in [('L',d['A'][:,-12:]),('B',d['B'][:,1:])]:
 ids=np.random.default_rng(334).permutation(g.index[g[k]<0])
 np.save(R/(k+'.npy'),ids)
 for j in range(0,len(ids),40):
  W=178 if k=='L' else 222
  im=Image.new('RGB',(W*5,8*108),'white');p=ImageDraw.Draw(im)
  for i,u in enumerate(ids[j:j+40]):
   x=i%5*W;y=i//5*108
   p.rectangle((x,y,x+W-1,y+107),fill='#f0f4f8' if i%2 else 'white',outline='#b8c5d3')
   p.text((x+1,y+1),str(i+1),fill='#445566')
   z=w[u]
   for l,(o,h,b,c) in enumerate(y+98-86*(z-z.min())/np.ptp(z)):
    xx=x+15+(l+.5)*(W-21)/len(z);col='#008070' if c<o else '#ca294a'
    p.line((xx,h,xx,b),fill=col,width=1)
    p.rectangle((xx-(4 if k=='L' else 2),min(o,c),xx+(4 if k=='L' else 2),max(o,c)+.8),fill=col)
  im.save(R/f'{k}{j//40}.png')
