"""MCP 服务器可视化功能实现"""

from typing import Any, Dict, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np
import os
import time
import uwr.visualizer._vis as uwr_vis
from uwr.datasets._core import base_data_binned

class UWRVisualizer:
    """封装可视化功能的类"""
    
    def __init__(self, output_dir: str = "cli_plot_output"):
        self._figure = None
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
    
    def generate_fit_plot(self,
                         fit_result: Dict[str, Any],
                         dataset: base_data_binned) -> Tuple[Optional[bytes], Optional[str]]:
        """生成拟合结果图表
        
        Args:
            fit_result: 拟合结果字典
            dataset: 数据集对象
            
        Returns:
            (图表图像的字节数据, 文件路径)，出错时返回(None, None)
        """
        try:
            self._figure = plt.figure(figsize=(10, 6))
            ax = self._figure.add_subplot(111)
            
            # 绘制原始数据点
            x_data = dataset.get_energy_centers()
            y_data = dataset.get_counts()
            y_err = dataset.get_errors()
            ax.errorbar(x_data, y_data, yerr=y_err, fmt='o', label='Data')
            
            # 绘制拟合曲线
            x_fit = np.linspace(min(x_data), max(x_data), 100)
            y_fit = fit_result['model'](x_fit)
            ax.plot(x_fit, y_fit, '-', label='Fit')
            
            ax.set_xlabel('Energy')
            ax.set_ylabel('Counts')
            ax.set_title('Fit Result')
            ax.legend()
            ax.grid(True)
            
            # 保存文件并返回
            timestamp = int(time.time())
            filepath = os.path.join(self.output_dir, f"fit_plot_{timestamp}.png")
            plt.savefig(filepath)
            return self._figure_to_bytes(), filepath
        except Exception as e:
            print(f"Error generating fit plot: {e}")
            return None, None
        finally:
            plt.close(self._figure)
    
    def generate_residual_plot(self,
                              fit_result: Dict[str, Any],
                              dataset: base_data_binned) -> Tuple[Optional[bytes], Optional[str]]:
        """生成残差图表
        
        Args:
            fit_result: 拟合结果字典
            dataset: 数据集对象
            
        Returns:
            (图表图像的字节数据, 文件路径)，出错时返回(None, None)
        """
        try:
            self._figure = plt.figure(figsize=(10, 6))
            ax = self._figure.add_subplot(111)
            
            # 计算残差
            x_data = dataset.get_energy_centers()
            y_data = dataset.get_counts()
            y_fit = fit_result['model'](x_data)
            residuals = (y_data - y_fit) / dataset.get_errors()
            
            ax.plot(x_data, residuals, 'o')
            ax.axhline(0, color='black', linestyle='--')
            ax.set_xlabel('Energy')
            ax.set_ylabel('Normalized Residuals')
            ax.set_title('Residuals Plot')
            ax.grid(True)
            
            # 保存文件并返回
            timestamp = int(time.time())
            filepath = os.path.join(self.output_dir, f"residual_plot_{timestamp}.png")
            plt.savefig(filepath)
            return self._figure_to_bytes(), filepath
        except Exception as e:
            print(f"Error generating residual plot: {e}")
            return None, None
        finally:
            plt.close(self._figure)
    
    def generate_data_points_plot(self,
                                dataset: base_data_binned) -> Tuple[Optional[bytes], Optional[str]]:
        """生成原始数据点图表
        
        Args:
            dataset: 数据集对象
            
        Returns:
            (图表图像的字节数据, 文件路径)，出错时返回(None, None)
        """
        try:
            self._figure = plt.figure(figsize=(10, 6))
            ax = self._figure.add_subplot(111)
            
            x_data = dataset.get_energy_centers()
            y_data = dataset.get_counts()
            y_err = dataset.get_errors()
            
            ax.errorbar(x_data, y_data, yerr=y_err, fmt='o')
            ax.set_xlabel('Energy')
            ax.set_ylabel('Counts')
            ax.set_title('Data Points')
            ax.grid(True)
            
            # 保存文件并返回
            timestamp = int(time.time())
            filepath = os.path.join(self.output_dir, f"data_plot_{timestamp}.png")
            plt.savefig(filepath)
            return self._figure_to_bytes(), filepath
        except Exception as e:
            print(f"Error generating data plot: {e}")
            return None, None
        finally:
            plt.close(self._figure)
    
    def generate_confidence_plot(self,
                               fit_result: Dict[str, Any],
                               dataset: base_data_binned,
                               param1: str,
                               param2: str) -> Tuple[Optional[bytes], Optional[str]]:
        """生成参数置信区间图表
        
        Args:
            fit_result: 拟合结果字典
            dataset: 数据集对象
            param1: 第一个参数名
            param2: 第二个参数名
            
        Returns:
            (图表图像的字节数据, 文件路径)，出错时返回(None, None)
        """
        try:
            self._figure = plt.figure(figsize=(10, 6))
            ax = self._figure.add_subplot(111)
            
            # 获取参数轮廓数据
            if hasattr(fit_result['fitter'], 'get_contour'):
                x, y, z = fit_result['fitter'].get_contour(param1, param2)
                cs = ax.contour(x, y, z, levels=[1, 2, 3], colors=['blue', 'green', 'red'])
                ax.clabel(cs, inline=True, fontsize=10)
                ax.set_xlabel(param1)
                ax.set_ylabel(param2)
                ax.set_title(f'Confidence Contour: {param1} vs {param2}')
                ax.grid(True)
            
            # 保存文件并返回
            timestamp = int(time.time())
            filepath = os.path.join(self.output_dir, f"confidence_plot_{timestamp}.png")
            plt.savefig(filepath)
            return self._figure_to_bytes(), filepath
        except Exception as e:
            print(f"Error generating confidence plot: {e}")
            return None, None
        finally:
            plt.close(self._figure)
    
    def _figure_to_bytes(self) -> bytes:
        """将当前图表转换为PNG字节数据"""
        from io import BytesIO
        buf = BytesIO()
        self._figure.savefig(buf, format='png', dpi=100)
        buf.seek(0)
        return buf.getvalue()