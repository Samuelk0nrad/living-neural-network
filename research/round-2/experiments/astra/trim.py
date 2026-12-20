import numpy as np
from lab.life import live, Life, Phase, Wiring
from lab.api import Brain
from lab.plugs import Plugboard
import time
class Test(Brain):
 def __init__(self,seed):
  super().__init__(seed)
  self.b=Plugboard(); self.hist=[];self.runs=[];self.stale=0;self.t=0
 def attach(self,p):self.b.attach(p)
 def step(self,s,r,dt):
  x=self.b.read(s)
  if self.hist:
   if np.array_equal(x,self.hist[-1][0]):self.stale+=1
   else:
    if self.stale>=8:self.hist=[]
    self.stale=0
  u=self.rng.choice([-0.12,0.12],self.b.motor_size)
  self.hist.append((x,u))
  if len(self.hist)==14:self.runs.append((self.t,np.stack([y[0] for y in self.hist]),np.stack([y[1] for y in self.hist])))
  self.t+=1
  return self.b.write(u)
def solve(runs):
 t,x,u=zip(*runs)
 x,u=np.array(x),np.array(u)
 stable=np.where(x[:,0,:].std(0)<1.e-6)[0]
 x=x-x[:,0:1,:]
 d=np.diff(x,axis=1)
 m=u.shape[-1]
 B=[]; c=[]
 for j in stable:
  f=np.concatenate([np.ones_like(u[:,1:-1,:1]),u[:,1:-1],u[:,:-2],d[:,:-1,j,None],x[:,1:-1,j,None]],axis=2)
  f=f.reshape(-1,f.shape[-1]); y=d[:,1:,j].ravel()
  w=np.linalg.lstsq(f,y,rcond=None)[0]
  c.append(w[0]); B.append(w[1:1+m]+w[1+m:1+2*m])
 B=np.array(B); c=np.array(c)
 fit=np.linalg.lstsq(B,-c,rcond=None)[0]
 return t[-1]*.02,stable,fit,np.linalg.svd(B,compute_uv=False)
start=time.process_time()
for seed in range(3):
 b=Test(seed)
 rec=live(Life('test',(Phase('quad',1),)),seed,b)
 w=Wiring(seed,'#0')
 from lab.api import Port
 _,o,s=w.plug(Port('rotors','actuator',b.b.motor_size))
 print(seed,len(b.runs),rec.error)
 for count in (3,6,10,15):
  if count>len(b.runs): continue
  t,stable,fit,sv=solve(b.runs[:count])
  print(count,t,stable,(s*fit).round(5),sv.round(5))
print(time.process_time()-start)
