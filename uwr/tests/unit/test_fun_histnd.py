
import pytest
import numpy as np
import sys 
sys.path.append('/home/normal/code/uwr')
from uwr.util.fun import fun_hnd

def test_funnd_init():
    hnd = np.array([[1, 2], [3, 4]])
    edges = [np.array([0, 1]), np.array([0, 1])]
    
    fun = fun_hnd(hnd, edges)
    
    expected_hnd_shape = (4, 4)
    expected_edges = [np.array([-np.inf, 0, 1, np.inf]), np.array([-np.inf, 0, 1, np.inf])]
    
    assert fun._hnd.shape == expected_hnd_shape
    for i in range(len(edges)):
        np.testing.assert_array_equal(fun._edges[i], expected_edges[i])

def test_fun_nd_eval():
    hnd = np.array([[1, 2], [3, 4]])
    edges = [np.array([0, 1,3]), np.array([0, 1,4])]
    
    fun = fun_hnd(hnd, edges)
    
    xs = [0.5, 0.5]
    result = fun(*xs)
    
    expected_result = 1  # Adjust based on the actual behavior of your eval function
    
    assert result == expected_result

if __name__ == '__main__':
    pytest.main()