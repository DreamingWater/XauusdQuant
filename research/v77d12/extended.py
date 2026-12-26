"""Only after the primary simulation is invalidated by collateral constraints."""
from replay import *
import replay
if __name__=='__main__':
 guard()
 assert len(list(R.glob('*-curve.csv')))<120
 folder=R/'extended';folder.mkdir(exist_ok=True)
 replay.R=folder;replay.CASH=200000.
 replay.run()
 for path in R.glob('*-orders.csv'):
  assert path.read_bytes()==(folder/path.name).read_bytes(),path.name
 print('prior orders identical')
