import sys
import uwr
import numpy as np

def test_uwr_import():
    """Test that uwr module can be imported"""
    assert hasattr(uwr, '__version__')

def test_data_loading():
    """Test data loading functionality"""
    data_wcda = uwr.load("./data/wcda_mk_20210305_20220930")
    data_wcda.name = "wcda"
    
    circle = [np.deg2rad(83.63), np.deg2rad(22.02), np.deg2rad(4)]
    data_wcda.add_circle_sel(*circle)
    
    iergest_sel = np.arange(data_wcda.config_nergest)[1:]
    data_wcda.set_iergest(iergest_sel)
    
    assert data_wcda is not None

def test_model_creation():
    """Test model creation and optimization"""
    model_crab = uwr.logparabola() * uwr.gaus()
    model_crab.name = "crab"
    
    assert model_crab is not None
    assert hasattr(model_crab, 'unit')
    assert hasattr(model_crab, 'epiv')

def test_cost_function_and_optimization():
    """Test cost function creation and optimization"""
    data_wcda = uwr.load("./data/wcda_mk_20210305_20220930")
    data_wcda.add_circle_sel(np.deg2rad(83.63), np.deg2rad(22.02), np.deg2rad(4))
    data_wcda.set_iergest(np.arange(data_wcda.config_nergest)[1:])
    data_wcda.name = "wcda"
    model_crab = uwr.logparabola() * uwr.gaus()
    
    c = uwr.cost_likelihood(model_crab, data_wcda)
    m = uwr.fitter.get_minuit(c)
    
    # m.values["f0"] = 82
    # m.values["alpha"] = 1.5
    # m.values["beta"] = 0.07
    # m.values["ra0"] = 85.6
    # m.values["dec0"] = 23.18
    
    result = m.migrad(ncall=10000)
    assert result.valid


