import pytest
import matplotlib.pyplot as plt
import os
import numpy as np
import uwr

# 确保 matplotlib 使用非交互式后端，避免在测试期间弹出窗口
import matplotlib
matplotlib.use('Agg')

from uwr import models
from uwr import visualizer
from uwr.models.base_variable import variable # 导入 variable

# 创建测试输出目录
# 使用相对于当前工作目录的路径
output_dir = "tests/unit/visuals/output"
os.makedirs(output_dir, exist_ok=True)

@pytest.fixture(autouse=True)
def cleanup_plots():
    """在每个测试函数之前和之后清除 matplotlib 图形"""
    plt.close('all') # 关闭所有之前的图形
    yield
    plt.close('all') # 关闭测试后创建的图形

def test_plot_sed_powerlaw():
    """测试使用 powerlaw SED 模型绘制图形"""
    # 创建一个 powerlaw 模型实例，使用 variable 包装参数
    model_sed = models.sed.powerlaw(name="test_pl",
                                   f0=variable(name="f0", value=1e-12),
                                   alpha=variable(name="alpha", value=2.0),
                                   epiv=1.0) # epiv 通常是固定的，不需要包装

    # 调用 plot 函数
    ax = visualizer.vis.plot(model_sed)

    # 检查返回的是否是 Axes 对象
    assert isinstance(ax, plt.Axes)

    # 保存图形
    output_path = os.path.join(output_dir, "test_plot_sed_powerlaw.png")
    plt.savefig(output_path)
    print(f"Saved SED plot to: {os.path.abspath(output_path)}") # 打印绝对路径以便调试

    # 断言文件已创建
    assert os.path.exists(output_path)
    # 可选：检查文件大小是否大于零
    assert os.path.getsize(output_path) > 0

def test_plot_sed_logparabola():
    """测试使用 logparabola SED 模型绘制图形"""
    # 创建一个 logparabola 模型实例，使用 variable 包装参数
    model_sed = models.sed.logparabola(name="test_lp",
                                      f0=variable(name="f0", value=1e-12),
                                      alpha=variable(name="alpha", value=2.0),
                                      beta=variable(name="beta", value=0.5),
                                      epiv=1.0) # epiv 通常是固定的，不需要包装

    # 调用 plot 函数
    ax = visualizer.vis.plot(model_sed)

    # 检查返回的是否是 Axes 对象
    assert isinstance(ax, plt.Axes)

    # 保存图形
    output_path = os.path.join(output_dir, "test_plot_sed_logparabola.png")
    plt.savefig(output_path)
    print(f"Saved SED plot to: {os.path.abspath(output_path)}")

    # 断言文件已创建
    assert os.path.exists(output_path)
    assert os.path.getsize(output_path) > 0


def test_plot_space_gaus_ccrs():
    """测试使用 gaus 空间模型和 ccrs 库绘制图形"""
    # 创建一个 gaus 模型实例，使用 variable 包装参数
    model_space = models.space.gaus(name="test_gaus",
                                  ra0=variable(name="ra0", value=np.deg2rad(10)),
                                  dec0=variable(name="dec0", value=np.deg2rad(20)),
                                  sigma=variable(name="sigma", value=np.deg2rad(0.5)))

    # 定义绘图范围
    ramin, ramax = np.deg2rad(8), np.deg2rad(12)
    decmin, decmax = np.deg2rad(18), np.deg2rad(22)

    # 调用 plot 函数 (使用 ccrs 库)
    # 注意：plot 内部会调用 plot_space
    try:
        import cartopy.crs # 检查 cartopy 是否可用
        # 调用 plot 函数 (使用 ccrs 库)
        # 注意：plot 内部会调用 plot_space
        extent = (ramin, ramax, decmin, decmax) # Create extent tuple
        ax = visualizer.output.draw_model(model_space, extent=extent, library="ccrs") # Call draw_model with extent

        # 检查返回的是否是 Axes 对象 (或 GeoAxes)
        assert isinstance(ax, plt.Axes) # cartopy Axes 继承自 matplotlib Axes

        # 保存图形
        output_path_ccrs = os.path.join(output_dir, "test_plot_space_gaus_ccrs.png")
        plt.savefig(output_path_ccrs)
        print(f"Saved space plot (ccrs) to: {os.path.abspath(output_path_ccrs)}")

        # 断言文件已创建
        assert os.path.exists(output_path_ccrs)
        assert os.path.getsize(output_path_ccrs) > 0

    except ImportError:
        pytest.skip("cartopy is not installed, skipping ccrs test")


# def test_plot_space_gaus_root():
#     """测试使用 gaus 空间模型和 ROOT 库绘制图形"""
#     # 创建一个 gaus 模型实例
#     model_space = models.space.gaus(name="test_gaus_root", ra0=np.deg2rad(10), dec0=np.deg2rad(20), sigma=np.deg2rad(0.5))

#     # 定义绘图范围
#     ramin, ramax = np.deg2rad(8), np.deg2rad(12)
#     decmin, decmax = np.deg2rad(18), np.deg2rad(22)

#     try:
#         import ROOT
#         ROOT.gROOT.SetBatch(True) # 防止弹出窗口

#         # 创建一个 TCanvas 来绘制
#         canvas_name = f"canvas_{model_space.name}"
#         c1 = ROOT.TCanvas(canvas_name, canvas_name, 800, 600)

#         # 调用 plot 函数 (使用 ROOT 库)
#         # 注意：plot 内部会调用 plot_space，它会绘制到当前的 gPad
#         pad = visuals.vis.plot(model_space, ramin=ramin, ramax=ramax, decmin=decmin, decmax=decmax, library="ROOT")

#         # 检查返回的是否是 TPad 对象
#         assert isinstance(pad, ROOT.TPad)

#         # 保存图形
#         output_path_root = os.path.join(output_dir, "test_plot_space_gaus_root.png")
#         c1.SaveAs(output_path_root)
#         print(f"Saved space plot (ROOT) to: {os.path.abspath(output_path_root)}")

#         # 断言文件已创建
#         assert os.path.exists(output_path_root)
#         assert os.path.getsize(output_path_root) > 0

#     except ImportError:
#         pytest.skip("ROOT is not available, skipping ROOT test")
#     except Exception as e:
#         # 捕获 ROOT 可能抛出的其他异常
#         pytest.fail(f"ROOT plotting failed with error: {e}")


# 可以添加更多测试用例，例如：
# - 测试带有数据的绘图 (需要创建 uwr.datasets 的实例)
# - 测试其他 SED 和空间模型
# - 测试 plot_model 对组合模型的处理 (如果适用)
