import c_util

import numpy as np 

ras=np.deg2rad(np.linspace(0,40,400,endpoint=False))
decs=np.deg2rad(np.linspace(0,40,400,endpoint=False))
ras,decs=np.meshgrid(ras,decs,indexing="ij")

temp=c_util.get_neighbor(ras,decs,np.deg2rad(0.1),np.deg2rad(0.1),np.deg2rad(1))

#print(np.deg2rad(np.array([10.,10,10])).dtype)
#print(np.deg2rad(0.1).dtype)
print(temp[0].shape)
print(temp[1].shape)
