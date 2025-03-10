import scipy
import scipy.special 
import numpy as np 


from .. import xptool 


def i0e(xs):
    """
    Modified Bessel function of the first kind of order 0, exponentially scaled.

    Parameters
    ----------
    xs : array_like
        Argument of the function.

    Returns
    -------
    array_like
        The value of the modified Bessel function of the first kind of order 0,
        exponentially scaled.

    """
    xp=xptool.get_array_module(xs)
    if xp is not xp.cp:
        xscipy=xp.xscipy.get_array_module(xs)
        return xscipy.special.i0e(xs)
    else:
        jscipy=xp.jscipy
        cp=xp.cp 
        return cp.array(jscipy.special.i0e(xp.jnp.array(xs)))
        