"""UWR MCP 服务器入口点"""
from typing import Dict, List, Optional, Any, Union
from pydantic import BaseModel, ConfigDict
from server import UWRSERVER

# 保留数据模型定义（可能在其他地方有用）
class DatasetParameters(BaseModel):
    """数据集参数基类"""
    model_config = ConfigDict(extra="forbid")

class HUParameters(DatasetParameters):
    """HU数据集专用参数"""
    energy_bin_indices: List[int]

class Dataset(BaseModel):
    name: str
    description: Optional[str] = None
    parameters: Union[Dict[str, Any], DatasetParameters]

class ModelConfig(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    
    model_type: str
    parameters: Dict[str, float]

if __name__ == "__main__":
    # 使用指定的 Python 解释器路径
    server = UWRSERVER()
    server.run()
