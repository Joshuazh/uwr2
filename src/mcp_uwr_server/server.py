"""基于 fastmcp 的 MCP 服务器实现"""
from typing import Any, Dict, List, Optional
from fastmcp import FastMCP
from core import UWRCore
from visualization import UWRVisualizer

class UWRSERVER:
    """UWR MCP 服务器实现"""
    
    def __init__(self):
        self._core = UWRCore()
        self._visualizer = UWRVisualizer()
        self._mcp = FastMCP(
            name="UWR Analysis Server",
            base_path="/mcp",
            sse_endpoint="/mcp",
            instructions="""
This server provides UWR (Universe Watcher Recipes) data analysis and visualization tools.
Available tools include:
- list_predefined_models
- select_model
- combine_models
- get_current_model
- select_data
- list_datasets
- get_dataset_info
- set_constraints
- get_constraints
- set_param_bounds
- fix_param
- perform_fit
- get_fit_results
- generate_fit_plot
- generate_residual_plot
- generate_data_points_plot
- generate_confidence_plot
Please refer to tool docstrings for parameter details.
"""
        )
        
        # 注册工具
        self._register_tools()
    
    def _register_tools(self):
        """注册所有 MCP 工具"""
        
        @self._mcp.tool()
        def list_predefined_models() -> List[Dict[str, Any]]:
            """列出所有预定义模型"""
            return self._core.list_predefined_models()
        
        @self._mcp.tool()
        def select_model(model_config: Dict[str, Any]) -> Dict[str, Any]:
            """选择或创建模型"""
            self._core.create_model(model_config)
            return self._core.get_model_info()
        
        @self._mcp.tool()
        def combine_models(operation: str, models: List[Dict[str, Any]]) -> Dict[str, Any]:
            """组合多个模型"""
            self._core.combine_models(operation, models)
            return self._core.get_model_info()
        
        @self._mcp.tool()
        def get_current_model() -> Dict[str, Any]:
            """获取当前模型信息"""
            return self._core.get_model_info()
        
        @self._mcp.tool()
        def list_datasets() -> List[Dict[str, Any]]:
            """列出所有数据集"""
            return self._core.list_datasets()
        
        @self._mcp.tool()
        def select_data(data_config: Dict[str, Any]) -> str:
            """选择数据集"""
            return self._core.load_data(
                name=data_config['path'],
                parameters=data_config['parameters']
            )
        
        @self._mcp.tool()
        def get_dataset_info(dataset_id: str) -> Dict[str, Any]:
            """获取数据集信息"""
            return self._core.get_dataset_info(dataset_id)
        
        @self._mcp.tool()
        def get_fit_results() -> Optional[Dict[str, Any]]:
            """获取拟合结果"""
            if not hasattr(self._core, '_fitter') or self._core._fitter is None:
                return None
                
            return {
                "parameters": self._core._current_model.parameters,
                "errors": self._core._fitter.get_errors(),
                "statistic": self._core._fitter.get_statistic_value(),
                "ndf": self._core._fitter.get_ndf()
            }
        
        @self._mcp.tool()
        def set_constraints(constraints: Dict[str, Any]) -> None:
            """设置参数约束"""
            self._core.set_constraints(constraints)
        
        @self._mcp.tool()
        def get_constraints() -> Dict[str, Any]:
            """获取当前约束"""
            return self._core.get_constraints()
        
        @self._mcp.tool()
        def perform_fit(fit_config: Dict[str, Any]) -> Dict[str, Any]:
            """执行拟合
            
            Args:
                fit_config: 拟合配置字典，包含拟合参数
                
            Returns:
                拟合结果字典
            """
            return self._core.fit(fit_config)
        
        @self._mcp.tool()
        def generate_fit_plot(dataset_id: Optional[str] = None) -> bytes:
            """生成拟合图表
            
            Args:
                dataset_id: 可选的数据集ID，如果为None则使用当前数据集
                
            Returns:
                图表图像的字节数据
            """
            dataset = self._get_dataset(dataset_id)
            fit_result = {
                'model': self._core._current_model,
                'fitter': self._core._fitter
            }
            image_bytes, _ = self._visualizer.generate_fit_plot(fit_result, dataset)
            return image_bytes
        
        @self._mcp.tool()
        def generate_residual_plot(dataset_id: Optional[str] = None) -> bytes:
            """生成残差图表
            
            Args:
                dataset_id: 可选的数据集ID，如果为None则使用当前数据集
                
            Returns:
                图表图像的字节数据
            """
            dataset = self._get_dataset(dataset_id)
            fit_result = {
                'model': self._core._current_model,
                'fitter': self._core._fitter
            }
            image_bytes, _ = self._visualizer.generate_residual_plot(fit_result, dataset)
            return image_bytes
        
        @self._mcp.tool()
        def generate_data_points_plot(dataset_id: Optional[str] = None) -> bytes:
            """生成数据点图表
            
            Args:
                dataset_id: 可选的数据集ID，如果为None则使用当前数据集
                
            Returns:
                图表图像的字节数据
            """
            dataset = self._get_dataset(dataset_id)
            image_bytes, _ = self._visualizer.generate_data_points_plot(dataset)
            return image_bytes
        
        @self._mcp.tool()
        def generate_confidence_plot(param1: str, param2: str, dataset_id: Optional[str] = None) -> bytes:
            """生成置信区间图表
            
            Args:
                param1: 第一个参数名称
                param2: 第二个参数名称
                dataset_id: 可选的数据集ID，如果为None则使用当前数据集
                
            Returns:
                图表图像的字节数据
            """
            dataset = self._get_dataset(dataset_id)
            fit_result = {
                'model': self._core._current_model,
                'fitter': self._core._fitter
            }
            image_bytes, _ = self._visualizer.generate_confidence_plot(
                fit_result, dataset, param1, param2)
            return image_bytes
    
    def _get_dataset(self, dataset_id: Optional[str] = None):
        """获取数据集对象"""
        if dataset_id is None:
            return self._core._current_data
        dataset = self._core._loaded_datasets.get(dataset_id)
        if dataset is None:
            raise ValueError(f"Dataset not found: {dataset_id}")
        return dataset
    
    def run(self, **kwargs):
        """运行 MCP 服务器"""
        self._mcp.run(**kwargs)

if __name__ == "__main__":
    server = UWRSERVER()
    # UWRSERVER.run() # Runs with stdio transport by default
    server.run(transport="sse", host="127.0.0.1", port=8888, log_level="debug")