import numpy as np,sys
p=sys.path[0]+'/'
allz=np.vstack([np.load(p+'rank'+str(j)+'.npy') for j in range(3)])
for sel in (allz,allz[allz[:,2]==0],allz[allz[:,2]==1],allz[allz[:,4]>.05]):
 for t in range(0,60000,15000):
  z=sel[(sel[:,0]>=t)&(sel[:,0]<t+15000)]
  print(t,len(z),np.round(z[:,1:].mean(axis=0),4),np.round((z[:,8]>1).mean(),3))
 print()
