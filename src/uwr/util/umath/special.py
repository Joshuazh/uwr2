import autoray as ar
import numpy as np
import scipy.special

try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False
    cp = None
except ImportError:
    cp = None
    CUPY_AVAILABLE = False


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
    xp = ar.infer_backend(xs)
    
    if not CUPY_AVAILABLE or xp is not xp.cp:
        # 当cupy不可用或输入不是cupy数组时，使用numpy/scipy
        if hasattr(xp, 'xscipy'):
            xscipy = xp.xscipy.get_array_module(xs)
            return xscipy.special.i0e(xs)
        else:
            return scipy.special.i0e(np.asarray(xs))
    else:
        # 当cupy可用且输入是cupy数组时
        try:
            jscipy = xp.jscipy
            cp = xp.cp
            return cp.array(jscipy.special.i0e(xp.jnp.array(xs)))
        except Exception as e:
            raise ImportError(
                "cupy is required but not properly installed. "
                "Please install it via 'pip install cupy' or 'pip install uwr[gpu]'"
            ) from e
