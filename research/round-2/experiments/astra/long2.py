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
class Hover(Test):
 model=None
 def fit(self):
  t,x,u=zip(*self.runs)
  x,u=np.array(x),np.array(u)
  mask=np.zeros(x.shape[-1],bool)
  for p in self.b.plugged('sensor'):
   if p.modality=="vector" and (np.max(abs(x[:,0,self.b.slots[p.name]]))<1.e-6 or np.std(np.linalg.norm(x[:,:,self.b.slots[p.name]],axis=2))<1.e-6):mask[self.b.slots[p.name]]=True
  j=np.where((x[:,0,:].std(0)<1.e-6)&mask)[0]
  x=x[:,:,j]
  base=x[0,0]
  x=x-base
  d=np.diff(x,axis=1)
  n=len(j); m=u.shape[-1]
  f=np.concatenate([np.ones_like(u[:,1:-1,:1]),x[:,1:-1],d[:,:-1],u[:,:-2],u[:,1:-1]],axis=2)
  f=f.reshape(-1,f.shape[-1]);y=d[:,1:].reshape(-1,n)
  w=np.linalg.solve(f.T@f+1.e-6*np.eye(f.shape[-1]),f.T@y).T
  for r in range(n):
   keep=np.ones(f.shape[1],bool); keep[1+n:1+2*n]=False; keep[1+n+r]=True
   h=f[:,keep]; w[r]=0; w[r,keep]=np.linalg.solve(h.T@h+0.001*np.eye(h.shape[-1]),h.T@y[:,r])
  c=w[:,0]; M=w[:,1:-m]; N=w[:,-m:]
  trim=solve(self.runs)[2]
  A=np.vstack([M+np.eye(n,M.shape[1]),M,np.zeros((m,M.shape[1]))])
  B=np.vstack([N,N,np.eye(m)])
  Q=np.diag(np.repeat([1.,.01,0.],[n,n,m]))
  P=Q.copy()
  for _ in range(180):
   K=np.linalg.solve(B.T@P@B+.1*np.eye(m),B.T@P@A)
   P=Q+A.T@P@(A-B@K)
  print('fit',j,trim)
  self.model=j,base,trim,K
  self.bias=0.*trim
 def step(self,s,r,dt):
  out=super().step(s,r,dt)
  if self.model is None and len(self.runs)>=10:self.fit()
  if self.model is None:return out
  j,base,trim,K=self.model
  x=self.hist[-1][0][j]
  u=trim
  if len(self.hist)>1:
   y,a=self.hist[-2]
   u=np.clip(trim-K@np.r_[x-base,x-y[j],a-trim],-1,1)
  self.bias=np.clip(self.bias-.003*K[:,:len(j)]@(x-base),-.04,.04)
  u=np.clip(u+self.bias+.005*self.rng.choice([-1,1],len(u)),-1,1)
  self.hist[-1]=(self.hist[-1][0],u)
  return self.b.write(u)
start=time.process_time()
for seed in [2]:
 b=Hover(seed); rows=[]
 def watch(t,w,s,a,v):
  rows.append([w.time,w.crashes,w.longest,w.pos[2],np.linalg.norm(w.omega),np.linalg.norm(w.vel),w.rot[2,2],v])
 rec=live(Life('test',(Phase('quad',20),)),seed,b,watch=watch)
 print(seed,rec.error)
 z=np.array(rows); print("long",z[:,7].mean(),z[1500:,3].min(),z[1500:,3].max(),z[1500:,5].max()); print("last",z[-1,1],z[-1,3],z[-1500:,5].mean(),z[-1500:,6].mean())
 print('max seconds',np.bincount(z[:,1].astype(int)).max()*.02)
print(time.process_time()-start)
