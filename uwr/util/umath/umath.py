import scipy 
import numpy as np 
import numexpr as ne 
import warnings 
import logging 
from autoray import numpy as anp 
import scipy.integrate 

#from . import base 

from .. import xptool 

import math 



logger=logging.getLogger(__name__)


def integrate_gaus(sigma):
    return 2*math.pi*sigma**2

    if not isinstance(sigma,(int,float)):
        sigma=sigma.item()

    factor1=math.sqrt(2)*math.exp(-sigma**2/2)*math.pi**(3/2)*sigma
    if sigma<0.20944:
        np.seterr(all='raise')
        print(sigma,factor1)
        factor2=scipy.special.erfi(sigma/math.sqrt(2))
        return factor1*factor2
    

    else:
        temp1=scipy.special.erfi(sigma/math.sqrt(2))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            temp2=-scipy.special.erfi((1j*math.pi/2+sigma**2)/(math.sqrt(2)*sigma)).real

            result=factor1*(temp1+temp2)
        if result is np.nan:
            return 2*math.pi 
        elif result<=0:
            return 0
        elif result>=2*math.pi:
            return 2*math.pi
        else:
            return result


# def integrate_gaus(sigmas):
#     '''
#     integrate of gaus, over sphere
#     exp(-1/2*(dr**2/sigma**2))
#     '''
#     logger.debug("--speed influence-- always transfer to numpy")

#     is_float=isinstance(sigmas,(int,float))
#     if is_float:
#         sigmas=xptool.jnp.array([sigmas])
#     else:
#         is_cp=(xptool.get_array_module(sigmas) is xptool.cp)
#         if is_cp:
#             sigmas=xptool.asjnp(sigmas)

#     result=np.empty_like(sigmas)

#     # when sigma<12 deg, it has just 1e-18 relative error
#     # 0.0438649  (12 deg)**2
#     # 0.20944   12 deg


#     sigmas2=sigmas**2 

#     factor1=np.sqrt(2)*np.exp(-sigmas2/2)*math.pi**(3/2)*np.sqrt(sigmas2)

#     #factor2=np.empty_like(sigmas)
#     sel=sigmas<0.20944
    
#     sigmas_1=sigmas[sel]

#     #scipy=xscipy.get_array_module(sigmas)
#     temp=scipy.special.erfi(sigmas_1/np.sqrt(2))
#     result[sel]=factor1[sel]*temp
#     #factor2[sel]=temp
#     del temp

#     if not sel.all():
#         #scipy=scipy.get_array_module(sigmas)
#         temp1=scipy.special.erfi(sigmas[~sel]/np.sqrt(2))
#         with warnings.catch_warnings():
#             warnings.filterwarnings("ignore")
#             temp2=-scipy.special.erfi((1j*math.pi/2+sigmas2)/(np.sqrt(2)*sigmas)).real

#             temp=factor1[~sel]*(temp1+temp2)
#         np.nan_to_num(temp,copy=False,nan=2*math.pi)
#         temp=np.clip(temp,a_min=0,a_max=2*math.pi)
#         result[~sel]=temp

#     if is_float:
#         return float(result[0])
#     elif is_cp:
#         return xptool.ascupy(result)
#     else:
#         return result 

        

def multi(s_i,density,indexes_i,indexes_o,minlength=None,out=None):
    '''
    s_i: (N,)
    density: (M,)
    indexes_i: (M,), int
    indexes_o: (M,), int
    minlength: minlength of output

    density:value of a spare matrix, with index of indexes_i, indexes_o 

    like scipy.sparse.csr_array
    '''
    
    #sig_s=np.take(s_i,indexes_i,axis=-1)
    
    sig_s=s_i[indexes_i]*density
    #sig_s=sig_s*density
    sig_out=np.bincount(indexes_o,weights=sig_s,minlength=minlength)

    if out is not None:
        out[...]=sig_out.reshape(out.shape)
        return out 
    else:
        return sig_out

    

# if xp.cp is not None:
#     _distance_cupy=xp.cp.ElementwiseKernel(
#             'T ras1_rad, T decs1_rad, T ras2_rad, T decs2_rad',
#             'float64 dr',
#             '''
#             dr=2*asin(sqrt(sin((decs1_rad-decs2_rad)/2)**2+cos(decs1_rad)*cos(decs2_rad)*sin((ras1_rad-ras2_rad)/2)**2));
#             '''
#             ,
#             'distance'
#         )

if xptool.cp is  not None:
    #@xptool.cp.fuse
    def _distance_cupy(ras1_rad,decs1_rad,ras2_rad,decs2_rad):
        temp1=xptool.cp.sin((decs1_rad-decs2_rad)/2)
        temp2=xptool.cp.sin((ras1_rad-ras2_rad)/2)
        dr=2*xptool.cp.arcsin(xptool.cp.sqrt(temp1*temp1+xptool.cp.cos(decs1_rad)*xptool.cp.cos(decs2_rad)*temp2*temp2))
        return dr

def filter_by_distance(ras,decs,ra0,dec0,dr):
    r'''
    ras,decs: array-like
    ra0,dec0: float
    dr: float
    '''
    return distance(ras,decs,ra0,dec0)<dr

def distance(ras1_rad,decs1_rad,ras2_rad,decs2_rad):
    '''
    make sure, ras1_rad array-like
    '''
    
    #xps=[xptool.get_array_module(ras1_rad),xptool.get_array_module(decs1_rad),xptool.get_array_module(ras2_rad),xptool.get_array_module(decs2_rad)]
    #if all(xp is np for xp in xps):
    #if xp is np:

    # logger.debug(f"{ras1_rad} {decs1_rad} {ras2_rad} {decs2_rad}")
    # logger.debug(f"{type(ras1_rad)} {type(decs1_rad)} {type(ras2_rad)} {type(decs2_rad)}")
    
    
    #if xptool.is_contain_cp(ras1_rad,decs1_rad,ras2_rad,decs2_rad):
        #return 2*np.arcsin(np.sqrt(np.sin((decs1_rad-decs2_rad)/2)**2+np.cos(decs1_rad)*np.cos(decs2_rad)*np.sin((ras1_rad-ras2_rad)/2)**2))
        # ras1_rad=xptool.ascupy(ras1_rad)
        # ras2_rad=xptool.ascupy(ras2_rad)
        # decs1_rad=xptool.ascupy(decs1_rad)
        # decs2_rad=xptool.ascupy(decs2_rad)
    
    import autoray 
    backend=autoray.infer_backend(ras1_rad)
    if backend=="numpy":
        s="2*arcsin(sqrt(sin((decs1_rad-decs2_rad)/2)**2+cos(decs1_rad)*cos(decs2_rad)*sin((ras1_rad-ras2_rad)/2)**2))"
        return ne.evaluate(s)
    else:
        temp1=anp.sin((decs1_rad-decs2_rad)/2)**2
        temp2=anp.sin((ras1_rad-ras2_rad)/2)**2
        drs=2*anp.arcsin(anp.sqrt(temp1+anp.cos(decs1_rad)*anp.cos(decs2_rad)*temp2))
        #print("shape distance",drs.shape)
        # print("0 element",temp1.flatten()[0],temp2.flatten()[0],drs.flatten()[0])
        return drs
    # elif backend=="cupy":
    #     return _distance_cupy(ras1_rad,decs1_rad,ras2_rad,decs2_rad)
    # elif backend=="numpy":

    # else:
    #     return 2*anp.arcsin(anp.sqrt(anp.sin((decs1_rad-decs2_rad)/2)**2+anp.cos(decs1_rad)*anp.cos(decs2_rad)*anp.sin((ras1_rad-ras2_rad)/2)**2))
       


def fast_cos(x):
    '''
    x: array-like
    x <3 deg
    '''
    return ne.evaluate("1-x*x/2")



def nonzero_slice(hnd):
    shape=hnd.shape
    
    ndim=len(shape)
    slices=[]
    for i in range(ndim):
        axis=tuple(j for j in range(ndim) if j!=i)
        h1d=anp.sum(hnd,axis=axis)
        import autoray 
        backend=autoray.infer_backend(hnd)
        if backend =="torch":
            temp=anp.nonzero(h1d,as_tuple=True)[0]
        else:
            temp=anp.nonzero(h1d)[0]
        index_0,index_1=temp[0],temp[-1]
        slices.append(slice(index_0,index_1+1))
        #sel_ibin[i][index_0:index_1+1]=True
    
    slices=tuple(slices)
    return slices