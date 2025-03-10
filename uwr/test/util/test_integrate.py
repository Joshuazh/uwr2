import pytest
import numpy as np
import scipy.integrate

import sys 
sys.path.append('/home/normal/code/uwr')
from uwr.util.integrate import integrator
#, integrator_less_memory

# def test_integrator_less_memory_integrate():
#     def flux(x,y):
#         return x**2+y
    
#     nsample=10
#     x=np.linspace(0,10,nsample+1)
#     x=np.stack([x[:-1],x[1:]],axis=-1)
#     xs=[x,x]
    
#     result = integrator_less_memory.integrate(flux, *xs)
#     assert result.shape==(nsample,)


# def test_integrator_less_memory_integrate_sed():
#     def flux(epiv, x):
#         return x**2
    
#     epivs = np.linspace(0, 1, 10)
#     width_log10tev = 1
#     result = integrator_less_memory.integrate_sed(flux, epivs, width_log10tev)
    
#     k_scake = 10**width_log10tev
#     expected_result = np.array([flux(epiv, x) for epiv in epivs for x in np.linspace(1, k_scake, 1001)])
    
#     np.testing.assert_allclose(result, expected_result, rtol=1e-5)


from autoray import numpy as anp

def flux(xs,ys,zs):
    #return anp.ones_like(xs+ys+zs)
    return anp.exp(xs**2)+ys+zs**2
    
import scipy 


def test_integrator_integrate_grid():
    nbins = [700,100,100]
    domain = [[0, 1],[2,3],[10,13]]
    
    
    result = integrator.integrate_grid(flux, nbins, domain)
    
    expected_result,err=scipy.integrate.nquad(flux, domain)

    print(result.sum())
    print(expected_result)
    np.testing.assert_allclose(result.sum(), expected_result, rtol=1e-5)

def test_integrator_integrate():
    
    x=np.linspace(0,10,110)
    edge_x=np.stack([x[:-1],x[1:]],axis=-1)
    edge_x[0]=[0,1]
    edge_y=edge_x.copy()
    edge_y[0]=[2,3]
    edge_z=edge_x.copy()
    edge_z[0]=[10,13]
    axis=[edge_x,edge_y,edge_z]

    domain = [[0, 1],[2,3],[10,13]]
    expected_result,err=scipy.integrate.nquad(flux, domain)

    result = integrator.integrate(flux, *axis)
    
    print(result[0])
    print(expected_result)
    np.testing.assert_allclose(result[0], expected_result, rtol=1e-5)
    
    

if __name__ == '__main__':
    pytest.main()