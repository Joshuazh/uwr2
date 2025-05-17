import pytest
import uwr
import numpy as np
import logging

# Configure logging for tests if needed, or remove if too verbose for CI
# For pytest, consider using its built-in caplog fixture for checking logs
# or configuring logging via pytest.ini or conftest.py.
# This global logger setup can sometimes interfere with pytest's own log capture.
# For simplicity in this refactor, I'll keep a basic setup.
def setup_custom_logger(name="uwr.fitters", level=logging.DEBUG):
    """Sets up a custom logger."""
    logger = logging.getLogger(name)
    if not logger.handlers: # Avoid adding multiple handlers if fixture is called multiple times
        ch = logging.StreamHandler()
        ch.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
        logger.addHandler(ch)
    logger.setLevel(level)
    return logger

@pytest.fixture(scope="module")
def configured_logger():
    """Fixture for a configured logger."""
    return setup_custom_logger()

@pytest.fixture(scope="module")
def common_circle_params():
    """Common circle parameters for data selection."""
    return (np.deg2rad(83.63), np.deg2rad(22.02), np.deg2rad(3))

@pytest.fixture(scope="module")
def data_km2a(common_circle_params):
    """Fixture for KM2A data."""
    data = uwr.load("km2a_20210720_20220930")
    data.add_circle_sel(*common_circle_params)
    data.set_iergest([5, 6, 7, 8, 9, 10, 11, 12, 12]) # Note: duplicate 12, as in original
    data.backend = "torch"
    data.device = "cuda" # Consider making device configurable or skipping if no GPU
    return data

@pytest.fixture(scope="module")
def data_wcda(common_circle_params):
    """Fixture for WCDA data."""
    data = uwr.load("wcda_mk_20210305_20220930")
    data.add_circle_sel(*common_circle_params)
    data.set_iergest([1, 2, 3, 4, 5])
    data.backend = "torch"
    data.device = "cuda" # Consider making device configurable or skipping if no GPU
    return data

@pytest.fixture(scope="module")
def combined_model():
    """Fixture for the combined astrophysical model."""
    m_sed_crab = uwr.logparabola(f0=uwr.v("f0_crab"), alpha=uwr.v("alpha_crab"), beta=uwr.v("beta_crab"), epiv=10, unit=1e-14)
    m_space_crab = uwr.gaus(uwr.v("ra0_crab"), uwr.v("dec0_crab"), uwr.v("sigma_crab"))
    model_crab = m_sed_crab * m_space_crab

    m_sed_halo = uwr.powerecut(f0=uwr.v("f0_halo"), alpha=uwr.v("alpha_halo"), ecut=uwr.v("ecut_halo"), epiv=10, unit=1e-14)
    m_space_halo = uwr.gaus(uwr.v("ra0_halo"), uwr.v("dec0_halo"), uwr.v("sigma_halo"))
    model_halo = m_sed_halo * m_space_halo

    return model_crab + model_halo

@pytest.fixture
def minuit_fitter(combined_model, data_wcda, data_km2a, configured_logger):
    """Fixture for the Minuit fitter instance."""
    # Access the logger if needed, e.g., configured_logger.info("Setting up fitter")
    c_wcda = uwr.cost_likelihood(combined_model, data_wcda, r_class=uwr.responses.m3d, ksed=2)
    c_km2a = uwr.cost_likelihood(combined_model, data_km2a, r_class=uwr.responses.m3d, ksed=2)
    c = c_wcda + c_km2a
    m = uwr.fitters.get_minuit(c)

    # Initial values
    m.values["f0_crab"] = 10
    m.values["alpha_crab"] = 2.8
    m.values["beta_crab"] = 0.08
    m.values["ra0_crab"] = 83.63
    m.values["dec0_crab"] = 22.02
    m.values["sigma_crab"] = 0.1

    m.errors["f0_crab"] = 4
    m.errors["alpha_crab"] = 1
    m.errors["beta_crab"] = 0.1
    m.errors["ra0_crab"] = 0.1
    m.errors["dec0_crab"] = 0.1
    m.errors["sigma_crab"] = 0.1

    m.limits["f0_crab"] = (0, None)
    m.limits["alpha_crab"] = (0, 5)
    m.limits["beta_crab"] = (0, 2)
    m.limits["ra0_crab"] = (80, 86)
    m.limits["dec0_crab"] = (20, 24)
    m.limits["sigma_crab"] = (0, 1)

    m.values["f0_halo"] = 2
    m.values["alpha_halo"] = 1.5
    m.values["ecut_halo"] = 28
    m.values["ra0_halo"] = 85.63
    m.values["dec0_halo"] = 23.02
    m.values["sigma_halo"] = 1

    m.errors["f0_halo"] = 1
    m.errors["alpha_halo"] = 0.5
    m.errors["ecut_halo"] = 5
    m.errors["ra0_halo"] = 0.4
    m.errors["dec0_halo"] = 0.4
    # Assuming sigma_halo error was intended
    m.errors["sigma_halo"] = 0.5 # Example, adjust as needed

    m.limits["f0_halo"] = (0, None)
    m.limits["alpha_halo"] = (0, 5)
    m.limits["ecut_halo"] = (0, 100)
    m.limits["ra0_halo"] = (84, 86)
    m.limits["dec0_halo"] = (20, 24)
    m.limits["sigma_halo"] = (0, 2)

    m.throw_nan = True
    return m

def test_m3d_fit_validity(minuit_fitter, configured_logger):
    """
    Tests the M3D fitting process and asserts that the fit is valid.
    This test compares behavior with 'Hu's setup by running a similar fit.
    """
    configured_logger.info("Starting Migrad fit for M3D comparison.")
    result = minuit_fitter.migrad(ncall=10000) # Reduced ncall for faster tests, adjust if needed

    configured_logger.info(f"Fit result: {result}")
    # Basic assertion: check if the fit is valid
    assert result.valid, "Migrad fit was not valid."

    # Add more specific assertions if needed, e.g., checking parameter values or errors
    # For example:
    # assert abs(minuit_fitter.values["f0_crab"] - EXPECTED_F0_CRAB) < TOLERANCE
    # assert minuit_fitter.errors["f0_crab"] > 0

# Removed if __name__ == "__main__": block as pytest handles test discovery.
# Removed IPython.display import and usage.
# Removed commented-out plotting code, can be in a separate script for visualization.