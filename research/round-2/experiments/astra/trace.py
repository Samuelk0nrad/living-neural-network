import numpy as np, sys, time
from lab.life import live
from lab.suite import LIVES
from lab.brains.planner import Planner
seed=int(sys.argv[1])
for name in sys.argv[2:]:
 b=Planner(seed)
 rows=[]
 def watch(t,w,s,a,v):
  if name=='plug_motor':
   pos=w.pos
   lim=abs(pos)>=1.5
   cmd=w._thrust(a)
   err=abs(w.target-pos)
  else:
   pos=w.angles
   lim=(pos<=[-2.5,.2])|(pos>=[2.5,2.8])
   cmd=a['muscles']
   err=abs(s['eye'])
  rows.append([v,*lim,*abs(cmd),*err,b.log['babble'],b.log['fwd_err']**.5,b.log['val_err']**.5,np.linalg.norm(b.val.W),np.linalg.norm(b.fwd.W),*pos,*cmd])
  if t%3000==2999:
   print(name,seed,t//3000+1,np.round(np.mean(rows[-3000:],axis=0),3),flush=True)
 start=time.process_time()
 rec=live(LIVES[name],seed,b,watch=watch)
 print('end',name,rec.error,time.process_time()-start,flush=True)
 np.save(sys.path[0]+'/'+name+str(seed),rows)
