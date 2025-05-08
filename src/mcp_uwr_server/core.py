"""MCP 服务器核心功能实现，封装 uwr 包功能"""

from typing import Any, Dict, List, Optional, Type
import uwr.models._core_model as uwr_models
import uwr.models.predefined as uwr_predefined
import uwr.datasets._core as uwr_data
from uwr import list_datasets
import uwr.fitters._fitter as uwr_fitter
from uwr.datasets._data_hu import data_hu
import json
import os

class UWRCore:
    """封装 uwr 包核心功能的类"""
    
    def __init__(self):
        self._current_data = None  # 当前选中的数据
        self._loaded_datasets = {}  # 已加载的数据集 {id: dataset}
        self._current_model = None  # 当前模型实例
        self._fitter = None
        self._predefined_models = {}  # 预定义模型类 {name: model_class}
        self._load_predefined_models()
    
    def _load_predefined_models(self) -> None:
        """加载所有预定义模型类"""
        for model_class in uwr_predefined.predefined_models:
            self._predefined_models[model_class.__name__] = model_class
    
    def list_predefined_models(self) -> Dict[str, str]:
        """列出所有预定义模型
        
        Returns:
            包含模型名称和描述的字典
        """
        return {
            name: model_class.__doc__.strip().split('\n')[0] if model_class.__doc__ else ""
            for name, model_class in self._predefined_models.items()
        }
    
    def _get_dataset_path(self, dataset_name: str) -> str:
        """获取数据集的绝对路径
        
        Args:
            dataset_name: 数据集名称
            
        Returns:
            数据集目录的绝对路径
        """
        datasets = list_datasets()
        if dataset_name not in datasets:
            raise ValueError(f"Dataset not found: {dataset_name}")
        return datasets[dataset_name]
    
    def _apply_data_hu_selection(self, data_hu_object: data_hu, params: Dict[str, Any]) -> None:
        """应用 data_hu 数据的选择条件
        
        Args:
            data_hu_object: data_hu 实例
            params: 参数字典，可能包含:
                - circle_sel: {"lon": float, "lat": float, "radius": float}
                - circle_del: {"lon": float, "lat": float, "radius": float}
                - energy_range: {"emin": float, "emax": float}
        """
        if 'circle_sel' in params:
            sel = params['circle_sel']
            data_hu_object.add_circle_sel(sel['lon'], sel['lat'], sel['radius'])
            
        if 'circle_del' in params:
            sel = params['circle_del']
            data_hu_object.add_circle_del(sel['lon'], sel['lat'], sel['radius'])
            
        if 'energy_bin_indices' in params:
            indices = params.get('energy_bin_indices')
            if indices is not None:
                if not isinstance(indices, list) or not all(isinstance(i, int) for i in indices):
                    # self.logger.error(f"Invalid energy_bin_indices type: {indices}")
                    raise ValueError("energy_bin_indices must be a list of integers or null.")
                
                # 可选：添加索引范围验证
                # if data_hu_object.config_nergest is not None:
                #     for idx in indices:
                #         if not (0 <= idx < data_hu_object.config_nergest):
                #             # self.logger.error(f"Energy bin index {idx} out of range (0-{data_hu_object.config_nergest-1})")
                #             raise ValueError(f"Energy bin index {idx} is out of range (0-{data_hu_object.config_nergest-1}).")
                
                try:
                    # self.logger.debug(f"Calling set_iergest with indices: {indices}")
                    data_hu_object.set_iergest(indices)
                except Exception as e:
                    # self.logger.error(f"Error calling set_iergest with indices {indices}: {e}")
                    raise ValueError(f"Failed to set energy bin indices: {str(e)}") from e
            else:
                # indices is None, select all
                # self.logger.debug("Calling set_iergest with None (select all energy bins)")
                data_hu_object.set_iergest(None)
    
    def load_data(self, name: str, parameters: Dict[str, Any]) -> str:
        """加载观测数据
        
        Args:
            name: 数据集名称
            parameters: 参数字典，用于数据筛选
                
        Returns:
            加载数据集的唯一ID
        """
        # 获取数据集路径
        dataset_path = self._get_dataset_path(name)
        
        # 读取 config.json 获取数据集类型
        config_path = os.path.join(dataset_path, 'config.json')
        try:
            with open(config_path) as f:
                config = json.load(f)
            dataset_type = config.get('type')
            if not dataset_type:
                raise ValueError(f"Missing 'type' in config.json for dataset: {name}")
        except Exception as e:
            raise ValueError(f"Failed to read config.json for dataset {name}: {str(e)}")
        
        # 根据类型处理数据
        if dataset_type == "dataset_hu":
            data_object = data_hu(dataset_path)
            self._apply_data_hu_selection(data_object, parameters)
        else:
            raise NotImplementedError(f"Dataset type '{dataset_type}' is not supported yet.")
            
        # 生成唯一ID并存储
        dataset_id = f"dataset_{len(self._loaded_datasets)+1}"
        self._loaded_datasets[dataset_id] = data_object
        self._current_data = data_object
        
        return dataset_id
        
    def _apply_selection(self, dataset: Any, selection: Dict[str, Any]) -> Any:
        """应用数据选择条件
        
        Args:
            dataset: 原始数据集
            selection: 选择条件字典，包含:
                - energy_range: [min, max] 能量范围
                - time_range: [start, end] 时间范围
                - region: 空间区域选择
                
        Returns:
            筛选后的数据集
        """
        # 能量范围筛选
        if 'energy_range' in selection:
            emin, emax = selection['energy_range']
            dataset = dataset.select_energy(emin, emax)
            
        # 时间范围筛选
        if 'time_range' in selection:
            tstart, tend = selection['time_range']
            dataset = dataset.select_time(tstart, tend)
            
        # 空间区域筛选
        if 'region' in selection:
            dataset = dataset.select_region(selection['region'])
            
        return dataset
        
    def list_datasets(self) -> Dict[str, Any]:
        """列出所有已加载的数据集
        
        优先返回 uwr.list_datasets() 发现的可用数据集，
        如果没有则返回已加载的数据集信息
        
        Returns:
            包含数据集名称和路径的字典，或已加载数据集的信息
        """
        try:
            # 尝试获取 uwr 发现的数据集
            datasets = list_datasets()
            print(f"DEBUG core.py: uwr.list_datasets() raw output: {datasets}")
            if datasets:
                return datasets
        except Exception as e:
            print(f"Warning: Failed to call uwr.list_datasets(): {e}")
            
        # 返回已加载的数据集作为后备
        final_result = {
            id: {
                'size': len(dataset),
                'type': type(dataset).__name__
            }
            for id, dataset in self._loaded_datasets.items()
        }
        print(f"DEBUG core.py: UWRCreator.list_datasets is returning: {final_result}")
        return final_result
        
    def get_dataset_info(self, dataset_id: str) -> Dict[str, Any]:
        """获取指定数据集的详细信息
        
        Args:
            dataset_id: 数据集ID
            
        Returns:
            包含数据集详细信息的字典
        """
        dataset = self._loaded_datasets.get(dataset_id)
        if dataset is None:
            raise ValueError(f"Dataset not found: {dataset_id}")
            
        return {
            'id': dataset_id,
            'size': len(dataset),
            'energy_range': dataset.get_energy_range(),
            'time_range': dataset.get_time_range(),
            'region': dataset.get_region()
        }
    
    def create_model(self, model_config: Dict[str, Any]) -> None:
        """创建或选择模型
        
        支持两种方式创建模型：
        1. 通过名称选择预定义模型
        2. 通过JSON配置动态构建模型
        
        Args:
            model_config: 模型配置字典，包含以下可选键：
                - name: 预定义模型名称
                - json: 模型JSON配置
                - parameters: 初始参数值
        """
        if 'name' in model_config:
            # 通过名称选择预定义模型
            model_class = self._predefined_models.get(model_config['name'])
            if model_class is None:
                raise ValueError(f"Unknown model name: {model_config['name']}")
            self._current_model = model_class()
        elif 'json' in model_config:
            # 通过JSON配置创建模型
            model_info = json.loads(model_config['json'])
            self._current_model = uwr_models.create(model_info)
        else:
            raise ValueError("Model config must contain either 'name' or 'json'")
            
        # 设置初始参数
        if 'parameters' in model_config:
            self._current_model.parameters = model_config['parameters']
    
    def combine_models(self, operation: str, model_configs: List[Dict[str, Any]]) -> None:
        """组合多个模型
        
        Args:
            operation: 组合操作 ('add', 'multiply')
            model_configs: 模型配置列表
        """
        models = []
        for config in model_configs:
            self.create_model(config)
            models.append(self._current_model)
            
        if operation == 'add':
            self._current_model = sum(models[1:], models[0])
        elif operation == 'multiply':
            result = models[0]
            for model in models[1:]:
                result *= model
            self._current_model = result
        else:
            raise ValueError(f"Unknown operation: {operation}")
    
    def get_model_info(self) -> Dict[str, Any]:
        """获取当前模型信息
        
        Returns:
            包含模型名称、参数和配置的字典
        """
        if self._current_model is None:
            return {}
            
        return {
            'name': self._current_model.name,
            'parameters': self._current_model.parameters,
            'config': self._current_model.get_json()
        }
    
    def set_constraints(self, constraints: Dict[str, Any]) -> None:
        """设置模型参数约束
        
        支持以下约束类型:
        1. 参数边界: {"param_name": {"min": value, "max": value}}
        2. 参数固定: {"param_name": {"fixed": True/False}}
        3. 参数值设置: {"param_name": {"value": value}}
        
        Args:
            constraints: 约束条件字典，格式为:
                {
                    "param_name1": {
                        "min": 最小值,  # 可选
                        "max": 最大值,  # 可选
                        "fixed": True/False,  # 可选
                        "value": 固定值  # 可选
                    },
                    ...
                }
        """
        if self._current_model is None:
            raise ValueError("No model selected")
            
        for param_name, constraint in constraints.items():
            # 设置参数边界
            if "min" in constraint or "max" in constraint:
                min_val = constraint.get("min")
                max_val = constraint.get("max")
                self._current_model.set_param_bounds(param_name, min_val, max_val)
                
            # 固定或释放参数
            if "fixed" in constraint:
                self._current_model.fix_param(param_name, constraint["fixed"])
                
            # 设置参数值
            if "value" in constraint:
                self._current_model.set_param_value(param_name, constraint["value"])
    
    def get_constraints(self) -> Dict[str, Any]:
        """获取当前模型的所有参数约束状态
        
        Returns:
            包含每个参数约束状态的字典，格式为:
            {
                "param_name1": {
                    "min": 最小值或None,
                    "max": 最大值或None,
                    "fixed": 是否固定,
                    "value": 当前值
                },
                ...
            }
        """
        if self._current_model is None:
            return {}
            
        constraints = {}
        for param in self._current_model.parameters:
            constraints[param.name] = {
                "min": param.min,
                "max": param.max,
                "fixed": param.fixed,
                "value": param.value
            }
        return constraints
    
    def fit(self, fit_config: Dict[str, Any]) -> Dict[str, Any]:
        """执行参数拟合
        
        Args:
            fit_config: 拟合配置字典，包含:
                - statistic: 统计量类型 ('chi2' 或 'likelihood')
                - optimizer: 优化器配置 (可选)
                - dataset_id: 使用的数据集ID (可选)
                
        Returns:
            包含拟合结果的字典，格式为:
            {
                "success": 是否成功,
                "parameters": 优化后的参数值,
                "errors": 参数误差,
                "statistic": 最终统计量值,
                "ndf": 自由度,
                "covariance": 协方差矩阵 (可选),
                "message": 状态消息
            }
        """
        if self._current_model is None:
            raise ValueError("No model selected for fitting")
            
        # 获取数据集
        dataset = self._current_data
        if 'dataset_id' in fit_config:
            dataset = self._loaded_datasets.get(fit_config['dataset_id'])
            if dataset is None:
                raise ValueError(f"Dataset not found: {fit_config['dataset_id']}")
        
        # 初始化 fitter
        self._fitter = uwr_fitter.fitter(
            model=self._current_model,
            data=dataset,
            statistic=fit_config.get('statistic', 'chi2')
        )
        
        # 执行拟合
        result = self._fitter.fit()
        
        # 提取拟合结果
        fit_result = {
            "success": result.success,
            "parameters": result.parameters,
            "errors": result.errors,
            "statistic": result.statistic_value,
            "ndf": result.ndf,
            "message": result.message
        }
        
        # 可选: 添加协方差矩阵
        if result.covariance is not None:
            fit_result["covariance"] = result.covariance.tolist()
            
        return fit_result
        
def get_fitter_status(self) -> Dict[str, Any]:
    """获取当前拟合器状态
    
    Returns:
        包含拟合器状态的字典，格式为:
        {
            "has_fitter": 是否有活动的拟合器,
            "statistic": 当前统计量类型,
            "last_fit_success": 最后一次拟合是否成功,
            "last_statistic": 最后一次拟合的统计量值,
            "last_ndf": 最后一次拟合的自由度
        }
    """
    if self._fitter is None:
        return {
            "has_fitter": False,
            "statistic": None,
            "last_fit_success": None,
            "last_statistic": None,
            "last_ndf": None
        }
        
    return {
        "has_fitter": True,
        "statistic": self._fitter.statistic,
        "last_fit_success": getattr(self._fitter, "last_fit_success", None),
        "last_statistic": getattr(self._fitter, "last_statistic", None),
        "last_ndf": getattr(self._fitter, "last_ndf", None)
    }