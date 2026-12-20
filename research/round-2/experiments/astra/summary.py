import numpy as np,sys
p=sys.path[0]+'/'
for name in ['plug_motor','arm']:
 main=np.array([np.load(p+name+str(j)+'.npy') for j in range(3)])
 for i in (range(3) if name=='plug_motor' else [-1,0,1,2]):
  for start in ([30000,45000] if name=='plug_motor' else [0,15000,30000,45000]):
   z=main[:,start:start+15000] if i==-1 else main[i,start:start+15000]
   z=z.reshape(-1,z.shape[-1]); stop=z[:,1:3].max(axis=1)>0
   print(name,i,start,np.round([z[:,0].mean(),stop.mean(),z[stop,0].mean() if stop.any() else 0,z[~stop,0].mean(),*z[:,3:12].mean(axis=0)],4))
