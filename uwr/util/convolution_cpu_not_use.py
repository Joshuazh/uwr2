import numpy as np 

from . import umath 


from .convolution_space import _convolution_space_old

class knernel(object):
    pass 


class gaus(knernel):
    def __init__(self,sigma):
        self.c=_convolution_space_old.gaus(sigma)
        
    def eval(self,dr):
        return self.c.eval(dr)
        
    


class gaus2(knernel):
    def __init__(self,sigma1,sigma2,z1):
        self.c=_convolution_space_old.gaus2(sigma1,sigma2,z1)
        
    def eval(self,dr):
        return self.c.eval(dr)
        

class matrix(object):
    def __init__(self,k,threshold):
        self.m=_convolution_space_old.matrix(k.k,threshold)
        
    def generate(self,ras_s,decs_s,ras,decs,ws_s=None,ws_obs=None):
        '''
        1-dim
        '''

        self.m.generate(ras_s,decs_s,ras,decs)
        if ws_s is not None:
            self.m.scale_with_s(ws_s)
        if ws_obs is not None:
            self.m.scale_with_obs(ws_obs)


    def __getattr__(self,key):
        return getattr(self.m,key)
