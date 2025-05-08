"""MCP 服务端点实现"""

from typing import Any, Dict, List, Optional, Tuple
from .core import UWRCore
from .visualization import UWRVisualizer

class UWRService:
    """提供 MCP 服务端点的类"""
    
    def __init__(self):
        self._core = UWRCore()
    
    def list_predefined_models(self) -> Dict[str, Any]:
        """列出所有预定义模型
        
        Returns:
            包含模型列表和状态的响应字典
        """
        try:
            models = self._core.list_predefined_models()
            return {
                "status": "success",
                "models": models
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}
    
    def select_model(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """模型选择服务端点
        
        支持两种方式:
        1. 通过名称选择预定义模型
        2. 通过JSON配置动态构建模型
        
        Args:
            request: 包含模型配置的请求字典，格式为:
                {
                    "model_config": {
                        "name": "预定义模型名称",  # 可选
                        "json": "模型JSON配置",    # 可选
                        "parameters": {...}        # 可选初始参数
                    }
                }
            
        Returns:
            包含操作结果的响应字典
        """
        try:
            self._core.create_model(request['model_config'])
            model_info = self._core.get_model_info()
            return {
                "status": "success",
                "message": "Model created successfully",
                "model": model_info
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}
    
    def combine_models(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """模型组合服务端点
        
        Args:
            request: 包含组合配置的请求字典，格式为:
                {
                    "operation": "add|multiply",
                    "models": [
                        {"model_config": {...}},  # 模型1配置
                        {"model_config": {...}}   # 模型2配置
                    ]
                }
            
        Returns:
            包含操作结果的响应字典
        """
        try:
            self._core.combine_models(
                request['operation'],
                [m['model_config'] for m in request['models']]
            )
            model_info = self._core.get_model_info()
            return {
                "status": "success",
                "message": "Models combined successfully",
                "model": model_info
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}
    
    def get_current_model(self) -> Dict[str, Any]:
        """获取当前模型详情
        
        Returns:
            包含模型详情的响应字典
        """
        try:
            model_info = self._core.get_model_info()
            return {
                "status": "success",
                "model": model_info
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}
    
    def select_data(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """数据选择服务端点
        
        Args:
            request: 包含数据配置的请求字典，格式为:
                {
                    "data_config": {
                        "path": "数据文件路径",
                        "format": "数据格式(fits/root/csv)",  # 可选
                        "selection": {  # 可选选择条件
                            "energy_range": [min, max],
                            "time_range": [start, end],
                            "region": "空间区域"
                        }
                    }
                }
            
        Returns:
            包含操作结果和数据集ID的响应字典
        """
        try:
            dataset_id = self._core.load_data(
                name=request['data_config']['path'],
                parameters=request['data_config']['parameters']
            )
            return {
                "status": "success",
                "message": "Data loaded successfully",
                "dataset_id": dataset_id
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}
            
    def list_datasets(self) -> Dict[str, Any]:
        """列出所有已加载的数据集
        
        Returns:
            包含数据集列表和状态的响应字典
        """
        try:
            datasets = self._core.list_datasets()
            return {
                "status": "success",
                "datasets": datasets
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}
            
    def get_dataset_info(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """获取指定数据集的详细信息
        
        Args:
            request: 包含数据集ID的请求字典，格式为:
                {
                    "dataset_id": "数据集ID"
                }
            
        Returns:
            包含数据集详细信息的响应字典
        """
        try:
            info = self._core.get_dataset_info(request['dataset_id'])
            return {
                "status": "success",
                "dataset": info
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}
            
    def get_fit_results(self) -> Dict[str, Any]:
        """获取最后一次拟合的结果
        
        Returns:
            包含拟合结果的响应字典，格式为:
            {
                "status": "success|error",
                "result": {
                    "parameters": 参数值字典,
                    "errors": 参数误差字典,
                    "statistic": 统计量值,
                    "ndf": 自由度
                } 或 None (如果没有拟合结果)
            }
        """
        try:
            if not hasattr(self._core, '_fitter') or self._core._fitter is None:
                return {
                    "status": "success",
                    "result": None,
                    "message": "No fit results available"
                }
                
            return {
                "status": "success",
                "result": {
                    "parameters": self._core._current_model.parameters,
                    "errors": self._core._fitter.get_errors(),
                    "statistic": self._core._fitter.get_statistic_value(),
                    "ndf": self._core._fitter.get_ndf()
                }
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}
    
    def set_constraints(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """批量设置变量约束
        
        Args:
            request: 包含约束条件的请求字典，格式为:
                {
                    "constraints": {
                        "param_name1": {
                            "min": 最小值,  # 可选
                            "max": 最大值,  # 可选
                            "fixed": True/False,  # 可选
                            "value": 固定值  # 可选
                        },
                        ...
                    }
                }
            
        Returns:
            包含操作结果的响应字典
        """
        try:
            self._core.set_constraints(request['constraints'])
            return {"status": "success", "message": "Constraints set successfully"}
        except Exception as e:
            return {"status": "error", "message": str(e)}
            
    def get_constraints(self) -> Dict[str, Any]:
        """获取当前模型的所有参数约束状态
        
        Returns:
            包含约束状态的响应字典，格式为:
            {
                "status": "success",
                "constraints": {
                    "param_name1": {
                        "min": 最小值或None,
                        "max": 最大值或None,
                        "fixed": 是否固定,
                        "value": 当前值
                    },
                    ...
                }
            }
        """
        try:
            constraints = self._core.get_constraints()
            return {
                "status": "success",
                "constraints": constraints
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def set_param_bounds(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """设置单个参数的边界
        
        Args:
            request: 包含参数边界设置的请求字典，格式为:
                {
                    "param_name": "参数名",
                    "min": 最小值,  # 可选
                    "max": 最大值   # 可选
                }
            
        Returns:
            包含操作结果的响应字典
        """
        try:
            self._core.set_constraints({
                request['param_name']: {
                    "min": request.get("min"),
                    "max": request.get("max")
                }
            })
            return {"status": "success", "message": "Parameter bounds set successfully"}
        except Exception as e:
            return {"status": "error", "message": str(e)}
            
    def fix_param(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """固定或释放单个参数
        
        Args:
            request: 包含参数固定设置的请求字典，格式为:
                {
                    "param_name": "参数名",
                    "fixed": True/False
                }
            
        Returns:
            包含操作结果的响应字典
        """
        try:
            self._core.set_constraints({
                request['param_name']: {
                    "fixed": request['fixed']
                }
            })
            return {"status": "success", "message": "Parameter fixed state updated"}
        except Exception as e:
            return {"status": "error", "message": str(e)}
    
    def perform_fit(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """拟合服务端点
        
        Args:
            request: 包含拟合配置的请求字典
            
        Returns:
            包含拟合结果的响应字典
        """
        try:
            fit_result = self._core.fit(request['fit_config'])
            return {
                "status": "success",
                "message": "Fit completed successfully",
                "result": fit_result
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}
            
    def generate_fit_plot(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """生成拟合曲线图服务端点
        
        Args:
            request: 包含数据集ID的请求字典，格式为:
                {
                    "dataset_id": "数据集ID"  # 可选，默认使用当前数据集
                }
                
        Returns:
            包含图表数据或文件路径的响应字典
        """
        try:
            # 获取数据集
            dataset = self._core._current_data
            if 'dataset_id' in request:
                dataset = self._core._loaded_datasets.get(request['dataset_id'])
                if dataset is None:
                    raise ValueError(f"Dataset not found: {request['dataset_id']}")
            
            # 获取拟合结果
            fit_result = {
                'model': self._core._current_model,
                'fitter': self._core._fitter
            }
            
            # 生成图表
            visualizer = UWRVisualizer()
            image_bytes, filepath = visualizer.generate_fit_plot(fit_result, dataset)
            
            return {
                "status": "success",
                "image_bytes": image_bytes,
                "filepath": filepath
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}
            
    def generate_residual_plot(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """生成残差图服务端点
        
        Args:
            request: 包含数据集ID的请求字典，格式为:
                {
                    "dataset_id": "数据集ID"  # 可选，默认使用当前数据集
                }
                
        Returns:
            包含图表数据或文件路径的响应字典
        """
        try:
            # 获取数据集
            dataset = self._core._current_data
            if 'dataset_id' in request:
                dataset = self._core._loaded_datasets.get(request['dataset_id'])
                if dataset is None:
                    raise ValueError(f"Dataset not found: {request['dataset_id']}")
            
            # 获取拟合结果
            fit_result = {
                'model': self._core._current_model,
                'fitter': self._core._fitter
            }
            
            # 生成图表
            visualizer = UWRVisualizer()
            image_bytes, filepath = visualizer.generate_residual_plot(fit_result, dataset)
            
            return {
                "status": "success",
                "image_bytes": image_bytes,
                "filepath": filepath
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}
            
    def generate_data_points_plot(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """生成原始数据点图服务端点
        
        Args:
            request: 包含数据集ID的请求字典，格式为:
                {
                    "dataset_id": "数据集ID"  # 可选，默认使用当前数据集
                }
                
        Returns:
            包含图表数据或文件路径的响应字典
        """
        try:
            # 获取数据集
            dataset = self._core._current_data
            if 'dataset_id' in request:
                dataset = self._core._loaded_datasets.get(request['dataset_id'])
                if dataset is None:
                    raise ValueError(f"Dataset not found: {request['dataset_id']}")
            
            # 生成图表
            visualizer = UWRVisualizer()
            image_bytes, filepath = visualizer.generate_data_points_plot(dataset)
            
            return {
                "status": "success",
                "image_bytes": image_bytes,
                "filepath": filepath
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}
            
    def generate_confidence_plot(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """生成置信区间图服务端点
        
        Args:
            request: 包含参数和数据集ID的请求字典，格式为:
                {
                    "param1": "第一个参数名",
                    "param2": "第二个参数名",
                    "dataset_id": "数据集ID"  # 可选，默认使用当前数据集
                }
                
        Returns:
            包含图表数据或文件路径的响应字典
        """
        try:
            # 获取数据集
            dataset = self._core._current_data
            if 'dataset_id' in request:
                dataset = self._core._loaded_datasets.get(request['dataset_id'])
                if dataset is None:
                    raise ValueError(f"Dataset not found: {request['dataset_id']}")
            
            # 获取拟合结果
            fit_result = {
                'model': self._core._current_model,
                'fitter': self._core._fitter
            }
            
            # 生成图表
            visualizer = UWRVisualizer()
            image_bytes, filepath = visualizer.generate_confidence_plot(
                fit_result)
            
        except ValueError as e:
            return {
                "status": "error",
                "message": str(e)
            }
        except Exception as e:
            return {
                "status": "error",
                "message": f"An unexpected error occurred: {str(e)}"
            }