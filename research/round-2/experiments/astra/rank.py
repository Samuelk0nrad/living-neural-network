from lab.life import live,Wiring
from lab.suite import LIVES
from lab.brains.planner import Planner
import numpy as np,sys,time,itertools
seed=int(sys.argv[1])
data=np.load(sys.path[0]+'/arm'+str(seed)+'.npy')
rows=[]
start=time.process_time()
w=Wiring(seed,'#0')
class Audit(Planner):
 t=0
 def _plan(self,z,d,zm,um):
  return np.zeros(2)
 def step(self,y,r,dt):
  super().step(y,r,dt)
  n,o,s=w.plugs['muscles']
  self.last_u=data[self.t,14:][o]*s
  if self.t%50==0 and self.t:
   assert abs(np.linalg.norm(self.fwd.W)-data[self.t,11])<1e-8
   self.rank()
  self.t+=1
  return self.board.write(self.last_u)
 def rank(self):
  z,d,*_=self._recent(self.board.mask('sensor'))
  u=np.array(list(itertools.product([-.9,-.4,0,.4,.9],repeat=2)))
  def scramble(x,p):
   n,o,s=w.plugs[p]
   return x[:,o]*s
  def raw(x,p):
   n,o,s=w.plugs[p]; v=np.empty(len(s)); v[o]=x[self.board.slots[n]]*s;return v
  a=data[self.t-1,12:14].copy()
  v=raw(z,'joints')[-2:]
  def reach(a):
   m=a.cumsum(axis=-1)
   return np.stack([np.cos(m).mean(axis=-1),np.sin(m).mean(axis=-1)],axis=-1)
  tar=raw(z,'eye')+reach(a)
  vals=np.zeros((4,len(u)))
  predmax=-100
  z,d=(np.tile(q,(len(u),1)) for q in [z,d])
  for k in range(25):
   v=v+.2*(u-v)
   a=a+.05*v
   stop=(a<[-2.5,.2])|(a>[2.5,2.8])
   a=np.clip(a,[-2.5,.2],[2.5,2.8]);v[stop]=0
   real=np.column_stack([scramble(np.column_stack([np.sin(a),np.cos(a),v]),'joints'),scramble(tar-reach(a),'eye')])
   d=self._fwd(z,d,scramble(u,'muscles'))@self.fwd.W.T
   z=np.clip(z+d,-5,5)
   def cost(x):
    return 1-2*np.tanh(np.linalg.norm(x[:,-2:],axis=1)/.4)
   def fitted(x):
    return self._val(x)@self.val.W[0]
   vals+=.98**k*np.array([cost(real),fitted(real),cost(z),fitted(z)])
   predmax=max(predmax,fitted(z).max())
  vals/=sum(.98**np.arange(25))
  best=vals[0].max()
  rows.append([self.t,data[self.t-1,0],data[self.t-1,1:3].max(),best,best-vals[0,12],*(best-vals[0,vals.argmax(axis=1)[1:]]),predmax,vals[3].max()])
def watch(t,body,*args):
 if not t:
  for p in body.ports(): w.plug(p)
b=Audit(seed)
# initialize matching wiring from observed aliases via the live runner
from lab.api import Port
for p in [Port('muscles','actuator',2),Port('joints','sensor',6),Port('eye','sensor',2)]:w.plug(p)
rec=live(LIVES['arm'],seed,b,watch=watch)
print(seed,rec.error,time.process_time()-start,np.max(abs(rec.valence-data[:,0])))
np.save(sys.path[0]+'/rank'+str(seed),rows)
