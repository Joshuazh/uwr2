import pytest
import numpy as np
import cartopy.crs as ccrs
from uwr.visuals._vis import vis, points, powerlaw
import cartopy.crs as ccrs

def test_plot_space_ccrs(mock_plt, sample_h2d):
    # 调用被测函数
    ax = vis.plot_space(
        sample_h2d, 
        ramin=0,
        ramax=1,
        decmin=0,
        decmax=1,
        library="ccrs",
        name="test_plot"
    )

    # 验证axes方法调用
    mock_plt.axes.assert_called_once()
    
    # 获取调用参数
    call_args = mock_plt.axes.call_args
    
    # 验证投影参数类型
    assert isinstance(call_args.kwargs.get('projection'), ccrs.AzimuthalEquidistant), \
        "应该使用AzimuthalEquidistant投影"
    
    # 验证坐标参数
    assert call_args.kwargs.get('central_longitude') is None, \
        "应该通过projection参数设置坐标"
    ax.imshow.assert_called_once_with(
        sample_h2d.T, 
        extent=[0.0, 57.29577951308232, 0.0, 57.29577951308232],
        origin='lower',
        transform=ccrs.PlateCarree(),
        cmap='jet'
    )
    ax.set_title.assert_called_with("test_plot")

def test_points_serialization():
    test_points = points(
        name="test_points",
        tevs=np.array([1.0, 2.0, 3.0]),
        fs=np.array([0.5, 0.4, 0.3]),
        fs_err=np.array([0.05, 0.04, 0.03])
    )
    
    # Test JSON serialization/deserialization
    json_data = test_points.get_json()
    new_points = points.create_from_json(json_data)
    
    assert new_points.name == test_points.name
    np.testing.assert_allclose(new_points.tevs, test_points.tevs)
    np.testing.assert_allclose(new_points.fs, test_points.fs)

def test_powerlaw_calculation():
    test_model = powerlaw(
        name="test_pl",
        values={"f0": 1e-12, "alpha": 2.0},
        epiv=1.0
    )
    tevs = np.array([0.1, 1.0, 10.0])
    
    # Verify power law calculation
    expected = 1e-12 * (tevs/1.0)**(-2.0)
    actual = test_model.get_ys(tevs)
    
    np.testing.assert_allclose(actual, expected, rtol=1e-9)
