from engine import *
def sample(v,mode,s=1,fee=0):
 t=np.array([0,1001,3000,5000,7000,9000,11000,13000,15000,301000,303000,601000,603000,3601001],dtype=np.int64)
 b=(100000+s*np.rint(1000*np.array(v+[v[-1]]*(len(t)-len(v))))).astype(np.int32)
 x=orders(t,b,b,0,s,1.,1000,float(fee),mode)
 assert x[0,0]==1 and x[-1,7]==0 and x[:,2].sum()==0
 assert (x[:,10]<=100.00001).all()
 return x
def test():
 for s in [-1,1]:
  x=sample([0,0,0],0,s,3)
  assert np.isclose(x[:,9].sum(),-2.91)
  x=sample([0,0,.4,.4,.8,.8,1],2,s)
  assert list(x[:,2])==[50,17,13,-80]
  assert np.isclose(x[:,9].sum(),50+17*.6+13*.2)
  x=sample([0,0,-.4,-.4,-.8,-.8,-1,-1.4],3,s)
  assert x[:,5].tolist()==[1,2,2,4] and x[:,7].max()==150 and x[:,9].sum()<-100
  x=sample([0,0,-.4,-1.1,-1.2],3,s)
  assert list(x[:,5])==[1,4]
  x=sample([0,0,.8,.2,.1,1],4,s)
  assert list(x[:,2])==[100,-50,-50] and np.isclose(x[:,9].sum(),55.)
  x=sample([0,0,.6,.6,1.2,1.2,0],5,s)
  assert list(x[:,2])==[100,-33,-33,-34] and np.isclose(x[:,9].sum(),59.4)
  assert list(sample([0,0,0],1,s)[:,2])==[50,25,25,-100]
  assert sample([0,0,.3],6,s)[0,2]==50
 t=np.arange(5,dtype=np.int64)*1000
 b=np.array([100000,101000,99000,102000,103000]);a=b+100
 e=np.zeros((4,14));e[:,0]=[0,1,2,4];e[:,2]=[10,5,-10,-5];e[:,3]=[100.1,101,99,103.1];e[:,8]=[100.1,101,100.1,101];e[:,9]=[0,0,-11,-10.5];e[:,12]=[1,-1,1,-1]
 m=mark(t,b,a,e,100000.,100000.)
 assert np.isclose(m[0],99978.5) and np.isclose(m[1],100009.) and np.isclose(m[3],30.5) and np.isclose(m[4],10.5)
 print('synthetic tests OK')
if __name__=='__main__':guard();test()
