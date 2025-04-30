import autoray as ar
import scipy 
import numpy as np 
import numexpr as ne 
import warnings 
import logging 
import autoray
from autoray import numpy as anp 
import scipy.integrate 
import numbers # Import numbers module to check for float type

import autoray
import math 



logger=logging.getLogger(__name__)



def calculate_significance(on_map, off_map,alpha):
    """Basic significance calculation (Li & Ma formula 17). Needs verification."""
    # Ensure inputs are numpy arrays
    on_map = autoray.to_numpy(on_map).astype(np.float64)
    off_map = autoray.to_numpy(off_map).astype(np.float64)

    # Avoid division by zero or log(0) issues
    on_safe = np.maximum(on_map, 1e-9)
    off_safe = np.maximum(off_map, 1e-9)
    alpha_safe = np.maximum(alpha, 1e-9)
    total_safe = on_safe + off_safe

    # Terms inside the logs
    log_term1_arg = ( (1 + alpha_safe) / alpha_safe ) * ( on_safe / total_safe )
    log_term2_arg = ( 1 + alpha_safe ) * ( off_safe / total_safe )

    # Calculate log terms, handling potential negative arguments from numerical instability
    log_term1 = np.log(np.maximum(log_term1_arg, 1e-9))
    log_term2 = np.log(np.maximum(log_term2_arg, 1e-9))

    significance_sq = 2 * (on_safe * log_term1 + off_safe * log_term2)

    # Calculate significance, handling potential negative sqrt arguments
    significance = np.sqrt(np.maximum(significance_sq, 0))

    # Apply sign based on excess (ON - alpha * OFF)
    significance *= np.sign(on_map - alpha_safe * off_map)

    return significance


def smooth(h2d,extent,radius,mode='uniform'):
    '''
    Smooth a 2D histogram using a Gaussian or uniform kernel.

    Parameters:
    h2d : numpy.ndarray
        The 2D histogram to be smoothed.
    extent : tuple
        The (ramin, ramax, decmin, decmax) extent of the histogram.
    radius : float
        The smoothing radius in the same units as the histogram axes.
    mode : str, optional
        The smoothing mode, either 'gaus' for Gaussian or 'uniform' for a uniform kernel. Default is 'gaus'.

    Returns:
    numpy.ndarray
        The smoothed 2D histogram.
    '''
    ramin,ramax,decmin,decmax=extent

    h2d=autoray.to_numpy(h2d)
    ramin=autoray.to_numpy(ramin)
    ramax=autoray.to_numpy(ramax)
    decmin=autoray.to_numpy(decmin)
    decmax=autoray.to_numpy(decmax)
    
    dec0=decmin+(decmax-decmin)/2
    width_ra=(ramax-ramin)/h2d.shape[0]
    width_dec=(decmax-decmin)/h2d.shape[1]
    sig_x=radius/math.cos(dec0)/width_ra
    sig_y=radius/width_dec
    if mode=='gaus':    
        kernel=scipy.ndimage.gaussian_filter(h2d,sigma=(sig_x,sig_y),order=0)
        return kernel
    elif mode=='uniform':
        # Use 'mirror' as 'const' might not be supported in all scipy versions
        ### to do ++++++++++++++++++++++
        # Create a disk-shaped kernel
        kernel_size_x = max(3, int(sig_x * 2))
        kernel_size_y = max(3, int(sig_y * 2))
        # Make sure sizes are odd
        kernel_size_x = kernel_size_x + 1 if kernel_size_x % 2 == 0 else kernel_size_x
        kernel_size_y = kernel_size_y + 1 if kernel_size_y % 2 == 0 else kernel_size_y
        center_x = kernel_size_x // 2
        center_y = kernel_size_y // 2
        y, x = np.ogrid[-center_y:kernel_size_y-center_y, -center_x:kernel_size_x-center_x]
        # Create elliptical mask to account for different scales in RA and Dec
        disk_mask = (x*x/center_x**2 + y*y/center_y**2) <= 1.0
        disk_kernel = np.zeros((kernel_size_y, kernel_size_x))
        disk_kernel[disk_mask] = 1.0
        # Normalize the kernel
        disk_kernel = disk_kernel / np.sum(disk_kernel)
        # Apply the convolution
        return scipy.ndimage.convolve(h2d, disk_kernel, mode='constant')

    else:
        raise ValueError("mode should be gaus or boxcar")
    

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
#         sigmas=autoray.jnp.array([sigmas])
#     else:
#         is_cp=(ar.infer_backend(sigmas) is ar.backend("cupy"))
#         if is_cp:
#             sigmas=autoray.asjnp(sigmas)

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
#         return ar.to_backend(..., "cupy")(result)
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

    


def filter_by_distance(ras,decs,ra0,dec0,dr):
    r'''
    ras,decs: array-like
    ra0,dec0: float
    dr: float
    '''
    return distance(ras,decs,ra0,dec0)<dr

@autoray.autojit # Try JIT compilation if available (e.g., with Numba if using numpy backend)
def distance(ra1,dec1,ra2,dec2):
    r'''
    distance between (ra1,dec1) and (ra2,dec2)
    all paras should be in rad
    return rad
    '''
    # Check if ra2/dec2 are Python floats and convert them to tensors like ra1 if needed
    # Use numbers.Real to catch float, int etc.
    if isinstance(ra2, numbers.Real):
        ra2_t = autoray.do('array', ra2, like=ra1)
    else:
        ra2_t = ra2 # Assume it's already a compatible tensor/array

    if isinstance(dec2, numbers.Real):
        dec2_t = autoray.do('array', dec2, like=ra1)
    else:
        dec2_t = dec2 # Assume it's already a compatible tensor/array

    # Use ra1 and dec1 directly, assuming they are tensors
    ra1_t = ra1
    dec1_t = dec1

    # Haversine formula - use potentially converted tensors
    dra = ra1_t - ra2_t
    ddec = dec1_t - dec2_t

    a = anp.sin(ddec / 2.0)**2 + anp.cos(dec1_t) * anp.cos(dec2_t) * anp.sin(dra / 2.0)**2

    # Ensure clip bounds are tensors with the same dtype and device as 'a'
    zero_bound = autoray.do('array', 0.0, like=a)
    one_bound = autoray.do('array', 1.0, like=a)

    # Clip argument to arcsin using tensor bounds
    a = anp.clip(a, zero_bound, one_bound)

    c = 2 * anp.arcsin(anp.sqrt(a))
    return c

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

