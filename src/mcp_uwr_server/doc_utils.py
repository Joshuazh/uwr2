"""文档字符串解析工具"""

import re
from typing import Dict, Optional

def parse_docstring(docstring: Optional[str]) -> Dict[str, str]:
    """解析文档字符串中的参数描述
    
    支持格式:
    1. Google风格 (Args:)
        Args:
            param1: 参数1描述
            param2: 参数2描述
            
    2. Numpy风格 (:param:)
        :param param1: 参数1描述
        :param param2: 参数2描述
        
    Args:
        docstring: 要解析的文档字符串
        
    Returns:
        参数字典 {参数名: 描述}
    """
    if not docstring:
        return {}
        
    param_descriptions = {}
    
    # 解析Google风格
    args_section = re.search(r'Args:\s*\n\s*(.+?)(?=\n\s*\w+:|$)', docstring, re.DOTALL)
    if args_section:
        for line in args_section.group(1).split('\n'):
            match = re.match(r'\s*(\w+)\s*:\s*(.+)', line.strip())
            if match:
                param_descriptions[match.group(1)] = match.group(2).strip()
    
    # 解析Numpy风格
    numpy_params = re.finditer(r':param\s+(\w+)\s*:\s*(.+?)(?=\n\s*:|$)', docstring)
    for match in numpy_params:
        param_descriptions[match.group(1)] = match.group(2).strip()
        
    return param_descriptions