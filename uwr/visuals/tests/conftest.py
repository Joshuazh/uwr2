import pytest
import numpy as np
from uwr.visuals._vis import vis, points

@pytest.fixture
def mock_plt(mocker):
    """Fixture to mock matplotlib components"""
    mock = mocker.patch('matplotlib.pyplot')
    mock.figure.return_value = mocker.Mock()
    mock_ax = mocker.Mock()
    # 设置axes方法返回值和gca方法
    mock.axes.return_value = (mock.figure.return_value, mock_ax)
    mock.figure.return_value.gca.return_value = mock_ax
    return mock

@pytest.fixture
def mock_root(mocker):
    """Fixture to mock ROOT components"""
    mocker.patch('ROOT.TH2D')
    mocker.patch('ROOT.gPad')
    return mocker.Mock()

@pytest.fixture
def sample_h2d():
    """Generate sample 2D histogram data"""
    return np.random.rand(10, 10)

@pytest.fixture
def test_points():
    """Create sample points data"""
    return points(
        name="test_points",
        tevs=np.array([1.0, 2.0, 3.0]),
        fs=np.array([0.5, 0.4, 0.3]),
        fs_err=np.array([0.05, 0.04, 0.03])
    )
