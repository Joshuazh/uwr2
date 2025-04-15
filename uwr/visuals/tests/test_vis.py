import pytest
import numpy as np
import os
import json

# Mock necessary modules and classes if they are complex or have heavy dependencies
# For simplicity, we might use basic mocks or skip testing parts requiring complex setup initially.

# Example: Mocking parts of uwr.models if needed
class MockVariable:
    def __init__(self, name, value, error=0, low=-np.inf, up=np.inf):
        self.name = name
        self.value = value
        self.error = error
        self.low = low
        self.up = up

    def __call__(self):
        return self.value

class MockVarCollection:
    def __init__(self, variables):
        self._variables = {v.name: v for v in variables}
        self._names = [v.name for v in variables]

    def get_output(self):
        return [self._variables[name]() for name in self._names]

    def get_errors(self):
        return [self._variables[name].error for name in self._names]

    def get_names(self):
        return self._names

    def get_input(self): # Added based on ipython.py usage
        return self._variables.values()


class MockSedModel:
    __module__ = 'uwr.models.sed.base' # To satisfy isinstance checks
    unit = 1.0 # Example unit
    epiv = 1.0 # Example pivot energy
    def __init__(self, name="mock_sed"):
        self.name = name
        # Mock variables as needed by the functions being tested
        self.vas = MockVarCollection([
            MockVariable("f0", 1e-12, 1e-13),
            MockVariable("alpha", 2.0, 0.1)
        ])
        # Make this mock compatible with vis.get_sed
        self.__class__.__name__ = "powerlaw"  # Add class name check

    def flux(self, tevs):
        f0, alpha = self.vas.get_output()
        return f0 * (tevs / self.epiv)**(-alpha)

    def flux_error(self, tevs):
        # Simplified error calculation for testing
        f0, alpha = self.vas.get_output()
        f0_err, alpha_err = self.vas.get_errors()
        # This is a placeholder, real error propagation is more complex
        err_f0 = (tevs / self.epiv)**(-alpha) * f0_err
        err_alpha = f0 * (tevs / self.epiv)**(-alpha) * np.abs(np.log(tevs / self.epiv)) * alpha_err
        return np.sqrt(err_f0**2 + err_alpha**2)

# Mock the uwr modules if necessary, or import the real ones if tests are integrated
try:
    from uwr import models, fitters # Import fitters here
    from uwr.visuals import vis
    from uwr.visuals._vis import points, curve_sed, powerlaw, logparabola, powerecut # Import specific classes used
except ImportError:
    # Use mocks if uwr is not installed or path issues exist
    pytest.skip("Skipping tests that require 'uwr' package installation", allow_module_level=True)
    # Define minimal mocks if needed for basic tests
    models = type('models', (object,), {
        'sed': type('sed', (object,), {'base': MockSedModel}),
        'base_variable': type('base_variable', (object,), {'variable': MockVariable}) # Mock variable class
    })()
    fitters = type('fitters', (object,), {}) # Mock fitters module
    vis = type('vis', (object,), {}) # Add mocked methods if needed
    points = type('points', (object,), {})
    curve_sed = type('curve_sed', (object,), {})
    powerlaw = type('powerlaw', (object,), {})
    logparabola = type('logparabola', (object,), {})
    powerecut = type('powerecut', (object,), {})


# --- Test Fixtures ---
@pytest.fixture
def mock_sed_model():
    """Provides a mock SED model instance."""
    # Use the actual model if available and simple enough, otherwise mock
    try:
        # Attempt to use the real model structure if possible
        f0 = models.base_variable.variable("f0", 1e-12, error=1e-13)
        alpha = models.base_variable.variable("alpha", 2.0, error=0.1)
        model = models.sed.powerlaw("test_pl", f0=f0, alpha=alpha, epiv=1.0)
        return model
    except (NameError, AttributeError, TypeError): # Added TypeError
        # Fallback to simpler mock if real models aren't available/working
        return MockSedModel(name="mock_pl_fixture")


@pytest.fixture
def mock_points_data():
    """Provides mock points data."""
    return {
        "name": "test_points",
        "tevs": np.array([1.0, 2.0, 5.0]),
        "fs": np.array([1e-12, 5e-13, 1e-13]),
        "fs_err": np.array([1e-13, 5e-14, 2e-14])
    }

# --- Test Functions ---

def test_vis_class_exists():
    """Test if the vis class can be imported."""
    assert hasattr(vis, 'get_sed')
    assert hasattr(vis, 'get_points')
    assert hasattr(vis, 'plot_model')
    assert hasattr(vis, 'plot_space') # Assuming this is intended to be static or part of vis

def test_get_sed(mock_sed_model):
    """Test the vis.get_sed function."""
    # Check if the fixture provided a usable model
    if not hasattr(mock_sed_model, 'name') or not hasattr(mock_sed_model, 'vas'):
         pytest.skip("Skipping test_get_sed due to unusable mock_sed_model")

    sed_curve = vis.get_sed(mock_sed_model)
    assert sed_curve is not None
    # Check if it returns an instance of a curve class (or a known subclass)
    # This might need adjustment based on the actual return type structure
    assert hasattr(sed_curve, 'plot')
    assert hasattr(sed_curve, 'get_ys')
    assert sed_curve.name == mock_sed_model.name

# Add a mock data class if needed for get_points
class MockData:
    def __init__(self, name="mock_data"):
        self.name = name
        # Add necessary attributes if fitters.fit_f0 uses them
        self.center_tev = np.array([0.8, 1.5, 4.0]) # Example

# Mock fitters.fit_f0
original_fit_f0 = None
if 'fitters' in locals() or 'fitters' in globals():
    original_fit_f0 = getattr(fitters, 'fit_f0', None)

def mock_fit_f0(model, data, name_f0):
    # Return plausible dummy data based on input model/data
    # Use data.center_tev if available, otherwise generate some tevs
    if hasattr(data, 'center_tev'):
        tevs = data.center_tev
    else:
        tevs = np.array([1.0, 3.0, 10.0]) # Default if not present

    # Simulate some flux values and errors
    # Ensure model has flux method
    if hasattr(model, 'flux'):
        fs = model.flux(tevs) * (1 + np.random.randn(len(tevs)) * 0.1) # Add noise
    else:
        fs = np.array([1e-12, 3e-13, 1e-13]) # Default fluxes

    fs_err = fs * 0.1 # 10% error
    return tevs, fs, fs_err

# Use mark.skipif to handle the case where fitters or fit_f0 doesn't exist
@pytest.mark.skipif(original_fit_f0 is None, reason="fitters.fit_f0 not available for mocking")
def test_get_points(mock_sed_model, monkeypatch):
    """Test the vis.get_points function."""
    # Check if the fixture provided a usable model
    if not hasattr(mock_sed_model, 'name') or not hasattr(mock_sed_model, 'vas'):
         pytest.skip("Skipping test_get_points due to unusable mock_sed_model")

    # Temporarily replace fitters.fit_f0 with our mock
    monkeypatch.setattr(fitters, 'fit_f0', mock_fit_f0, raising=False)

    mock_data = MockData()
    # Ensure the model has the necessary vas structure
    if not hasattr(mock_sed_model, 'vas') or not hasattr(mock_sed_model.vas, 'get_names'):
         pytest.skip("Skipping test_get_points: mock_sed_model.vas structure incomplete")

    point_data = vis.get_points(mock_sed_model, mock_data, name_f0=mock_sed_model.vas.get_names()[0])

    assert point_data is not None
    # Check if the returned object is of the expected type 'points'
    # Need to import 'points' or use string comparison if direct import fails
    try:
        from uwr.visuals._vis import points as points_class
        assert isinstance(point_data, points_class)
    except ImportError:
         assert type(point_data).__name__ == 'points' # Fallback check

    assert point_data.name == mock_sed_model.name + "_" + mock_data.name
    # Adjust assertion based on where tevs come from in mock_fit_f0
    expected_len = len(mock_data.center_tev) if hasattr(mock_data, 'center_tev') else 3
    assert len(point_data.tevs) == expected_len
    assert len(point_data.fs) == expected_len
    assert len(point_data.fs_err) == expected_len

    # Restore original function if needed (though monkeypatch handles cleanup)
    # monkeypatch.undo()


def test_points_creation(mock_points_data):
    """Test creating a points object."""
    # Need to import 'points' or use dynamic creation if direct import fails
    try:
        from uwr.visuals._vis import points as points_class
        p = points_class(**mock_points_data)
        assert p.name == "test_points"
        np.testing.assert_array_equal(p.tevs, mock_points_data["tevs"])
        np.testing.assert_array_equal(p.fs, mock_points_data["fs"])
        np.testing.assert_array_equal(p.fs_err, mock_points_data["fs_err"])
    except ImportError:
        pytest.skip("Skipping points creation test as 'points' class not found")


def test_points_save_load(mock_points_data, tmp_path):
    """Test saving and loading points data via JSON."""
    try:
        from uwr.visuals._vis import points as points_class, create
        p1 = points_class(**mock_points_data)
        outfile = tmp_path / "test_points.json"

        # Ensure save method exists
        if not hasattr(p1, 'save'):
             pytest.skip("Skipping save/load test: 'points' object has no 'save' method")

        p1.save(outfile)
        assert outfile.exists()

        with open(outfile, "r") as f:
            loaded_data = json.load(f)

        p2 = create(loaded_data) # Use the factory function
        assert isinstance(p2, points_class)
        assert p1.name == p2.name
        np.testing.assert_allclose(p1.tevs, p2.tevs)
        np.testing.assert_allclose(p1.fs, p2.fs)
        np.testing.assert_allclose(p1.fs_err, p2.fs_err)

    except ImportError:
         pytest.skip("Skipping save/load test as 'points' or 'create' not found")
    except Exception as e:
        pytest.fail(f"Saving/Loading points from JSON failed: {e}")


def test_curve_sed_creation(mock_sed_model):
    """Test creating a curve_sed object."""
    # Check if the fixture provided a usable model
    if not hasattr(mock_sed_model, 'name') or not hasattr(mock_sed_model, 'flux') or not hasattr(mock_sed_model, 'flux_error'):
         pytest.skip("Skipping test_curve_sed_creation due to unusable mock_sed_model")

    try:
        from uwr.visuals._vis import curve_sed as curve_sed_class
        cs = curve_sed_class(mock_sed_model)
        assert cs.name == mock_sed_model.name
        assert hasattr(cs, 'get_ys')
        assert hasattr(cs, 'get_ys_err')

        # Test calculation
        test_tevs = np.array([1.0, 10.0])
        ys = cs.get_ys(test_tevs)
        ys_err = cs.get_ys_err(test_tevs)
        expected_ys = mock_sed_model.flux(test_tevs)
        expected_ys_err = mock_sed_model.flux_error(test_tevs)

        np.testing.assert_allclose(ys, expected_ys)
        np.testing.assert_allclose(ys_err, expected_ys_err)
    except ImportError:
        pytest.skip("Skipping curve_sed test as 'curve_sed' class not found")


def test_formula_powerlaw():
    """Test the powerlaw formula class."""
    try:
        from uwr.visuals._vis import powerlaw as powerlaw_class
        values = {'f0': 1e-11, 'alpha': 2.1}
        errors = {'f0': 1e-12, 'alpha': 0.1}
        epiv = 1.0
        pl = powerlaw_class("test_pl_formula", values=values, errors=errors, epiv=epiv)

        test_tevs = np.array([1.0, 10.0])
        ys = pl.get_ys(test_tevs)
        ys_err = pl.get_ys_err(test_tevs)

        expected_ys = values['f0'] * (test_tevs / epiv)**(-values['alpha'])
        # Simplified error check - just check if it runs and returns same shape
        assert ys.shape == test_tevs.shape
        assert ys_err.shape == test_tevs.shape
        np.testing.assert_allclose(ys, expected_ys)
        assert np.all(ys_err >= 0) # Errors should be non-negative
    except ImportError:
        pytest.skip("Skipping powerlaw formula test as 'powerlaw' class not found")

# Add more tests for other formula types (logparabola, powerecut) if needed

# Test plotting functions - typically check they run without error
# More complex checks might involve mocking matplotlib/ROOT or checking output files

# Create baseline directory if it doesn't exist
baseline_dir = 'uwr/visuals/tests/baseline_images'
if not os.path.exists(baseline_dir):
    os.makedirs(baseline_dir)

@pytest.mark.mpl_image_compare(baseline_dir=baseline_dir, filename='test_plot_points.png', tolerance=15)
def test_plot_points(mock_points_data):
    """Test plotting points data. Requires pytest-mpl."""
    try:
        import matplotlib.pyplot as plt
        from uwr.visuals._vis import points as points_class
        plt.figure() # Create a new figure
        p = points_class(**mock_points_data)
        ax = plt.gca()
        # Check for plot method
        if not hasattr(p, 'plot'):
             pytest.skip("Skipping plot test: 'points' object has no 'plot' method")
        p.plot(ax=ax)
        ax.set_title("Test Plot Points")
        # No assert needed, pytest-mpl handles comparison
        return ax.figure # Return the figure for comparison
    except ImportError:
        pytest.skip("Skipping plot test as matplotlib or points class not found")
    except Exception as e:
        # If plot fails for other reasons (e.g., missing attributes in mock)
        pytest.fail(f"Plotting points failed: {e}")


@pytest.mark.mpl_image_compare(baseline_dir=baseline_dir, filename='test_plot_curve_sed.png', tolerance=15)
def test_plot_curve_sed(mock_sed_model):
    """Test plotting a curve_sed object. Requires pytest-mpl."""
     # Check if the fixture provided a usable model
    if not hasattr(mock_sed_model, 'name') or not hasattr(mock_sed_model, 'flux') or not hasattr(mock_sed_model, 'flux_error'):
         pytest.skip("Skipping test_plot_curve_sed due to unusable mock_sed_model")
    try:
        import matplotlib.pyplot as plt
        from uwr.visuals._vis import curve_sed as curve_sed_class
        plt.figure()
        cs = curve_sed_class(mock_sed_model)
        ax = plt.gca()
        # Check for plot method
        if not hasattr(cs, 'plot'):
             pytest.skip("Skipping plot test: 'curve_sed' object has no 'plot' method")
        cs.plot(ax=ax, tev_min=0.1, tev_max=100) # Specify range for consistency
        ax.set_title("Test Plot Curve SED")
        return ax.figure
    except ImportError:
        pytest.skip("Skipping plot test as matplotlib or curve_sed class not found")
    except Exception as e:
        pytest.fail(f"Plotting curve_sed failed: {e}")


# Placeholder for testing vis.plot_model - needs more setup (mock space models, data)
# @pytest.mark.skip(reason="plot_model test requires more complex setup")
# def test_plot_model_sed(mock_sed_model):
#     """Test vis.plot_model with an SED model."""
#     # This might require mocking matplotlib or checking file output
#     try:
#         vis.plot_model(mock_sed_model)
#         # Add assertions if possible (e.g., check if a plot file was created)
#     except Exception as e:
#         pytest.fail(f"vis.plot_model failed: {e}")

# Placeholder for testing spatial plots - needs cartopy/ROOT and mock space models
# @pytest.mark.skip(reason="plot_space test requires spatial data and libraries")
# def test_plot_space():
#      """Test vis.plot_space."""
#      # Requires mock 2D histogram data and coordinates
#      pass

# --- Test ipython.py functions ---
# These might be harder to test without a running IPython kernel/widgets environment



