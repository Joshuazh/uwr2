"""
日志工具模块，提供现代化的结构化日志解决方案。

此模块包含用于增强日志记录功能的工具，包括上下文管理器、计时器、进度报告等。
这些工具可以帮助开发者更好地追踪应用程序的执行流程、性能和错误情况。
"""

import time
import logging
import functools
import inspect
from typing import Optional, Dict, Any, Callable
from contextlib import contextmanager
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler
from rich.progress import Progress, TextColumn, BarColumn, TimeElapsedColumn, TimeRemainingColumn
from rich.panel import Panel


class LogContext:
    """日志上下文管理器类，提供结构化和上下文感知的日志记录功能"""
    
    def __init__(self, name: str = None, module_name: str = '__main__'):
        """
        初始化日志上下文
        
        Args:
            name: 日志记录器名称，默认为None（使用调用模块名称）
            module_name: 模块名称，用于获取默认日志记录器
        """
        self.logger_name = name or module_name
        self.logger = logging.getLogger(self.logger_name)
        self.console = Console()
        
    def configure(self, 
                 level: int = logging.INFO, 
                 logfile: Optional[Path] = None, 
                 propagate: bool = False,
                 use_rich: bool = True) -> logging.Logger:
        """
        配置日志记录器
        
        Args:
            level: 日志级别
            logfile: 可选的日志文件路径
            propagate: 是否允许日志向上传播
            use_rich: 是否使用Rich格式化输出
            
        Returns:
            配置好的日志记录器
        """
        # 设置基本日志级别
        self.logger.setLevel(level)
        
        # 清除现有处理器
        for handler in self.logger.handlers[:]:
            self.logger.removeHandler(handler)
        
        # 设置传播属性
        self.logger.propagate = propagate
        
        # 添加控制台处理器
        if use_rich:
            rich_handler = RichHandler(
                rich_tracebacks=True,
                console=self.console,
                show_time=True,
                show_level=True,
                show_path=True,
                enable_link_path=True,
                markup=True,
                log_time_format="[%Y-%m-%d %H:%M:%S]"
            )
            rich_handler.setLevel(level)
            self.logger.addHandler(rich_handler)
        else:
            console_handler = logging.StreamHandler()
            formatter = logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S"
            )
            console_handler.setFormatter(formatter)
            console_handler.setLevel(level)
            self.logger.addHandler(console_handler)
        
        # 添加文件处理器（如果提供了logfile）
        if logfile:
            try:
                logfile.parent.mkdir(parents=True, exist_ok=True)
                file_handler = logging.FileHandler(logfile)
                
                # 根据日志级别选择格式
                if level <= logging.DEBUG:
                    # 详细格式，包含更多上下文信息
                    formatter = logging.Formatter(
                        "%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(funcName)s - %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S"
                    )
                else:
                    # 标准格式
                    formatter = logging.Formatter(
                        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S"
                    )
                
                file_handler.setFormatter(formatter)
                file_handler.setLevel(level)
                self.logger.addHandler(file_handler)
                self.logger.info(f"日志已配置为输出到文件: {logfile.resolve()}")
            except Exception as e:
                self.console.print(f"[bold red]警告[/bold red]: 无法设置日志文件 '{logfile}': {e}", style="red")
        
        return self.logger
    
    @contextmanager
    def task_context(self, task_name: str, log_level: int = logging.INFO, extra_context: Dict[str, Any] = None):
        """
        创建任务上下文，记录任务开始、结束和执行时间
        
        Args:
            task_name: 任务名称
            log_level: 日志记录级别
            extra_context: 额外的上下文信息
            
        Yields:
            上下文字典，包含任务名称、开始时间等信息
        """
        start_time = time.time()
        context = {
            "task_name": task_name,
            "start_time": start_time
        }
        
        if extra_context:
            context.update(extra_context)
        
        # 记录任务开始
        self.logger.log(log_level, f"开始任务: {task_name}")
        
        try:
            yield context
        except Exception as e:
            # 记录异常
            self.logger.error(f"任务 {task_name} 失败: {e}", exc_info=True)
            raise
        finally:
            # 记录任务结束和耗时
            end_time = time.time()
            duration = end_time - start_time
            self.logger.log(log_level, f"完成任务: {task_name} (耗时: {duration:.3f}秒)")
    
    @contextmanager
    def progress_context(self, task_name: str, total: int, description: str = "进度"):
        """
        创建进度上下文，显示任务进度并记录相关信息
        
        Args:
            task_name: 任务名称
            total: 总步骤数
            description: 进度描述
            
        Yields:
            Progress对象，可用于更新进度
        """
        self.logger.info(f"开始任务: {task_name}")
        start_time = time.time()
        
        with Progress(
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=self.console
        ) as progress:
            task_id = progress.add_task(description, total=total)
            
            # 创建一个更新函数来推进进度并返回
            def update(advance: int = 1, description: str = None):
                if description:
                    progress.update(task_id, description=description)
                progress.update(task_id, advance=advance)
            
            try:
                yield update
            finally:
                # 确保进度条完成
                progress.update(task_id, completed=total)
                end_time = time.time()
                duration = end_time - start_time
                self.logger.info(f"完成任务: {task_name} (耗时: {duration:.3f}秒)")


def log_function_call(logger: Optional[logging.Logger] = None, level: int = logging.DEBUG):
    """
    装饰器：记录函数调用、参数和返回值
    
    Args:
        logger: 要使用的日志记录器，如果未提供则创建新的
        level: 日志级别
        
    Returns:
        装饰过的函数
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # 获取或创建日志记录器
            nonlocal logger
            if logger is None:
                logger = logging.getLogger(func.__module__)
            
            # 获取函数的参数名称
            sig = inspect.signature(func)
            bound_args = sig.bind(*args, **kwargs)
            bound_args.apply_defaults()
            
            # 格式化参数（限制长度以避免过长的日志）
            args_str = ", ".join(f"{k}={repr(v)[:50]}{'...' if len(repr(v)) > 50 else ''}" 
                               for k, v in bound_args.arguments.items())
            
            logger.log(level, f"调用 {func.__name__}({args_str})")
            
            start_time = time.time()
            try:
                result = func(*args, **kwargs)
                end_time = time.time()
                duration = end_time - start_time
                
                # 记录返回值（同样限制长度）
                result_str = repr(result)[:100] + ('...' if len(repr(result)) > 100 else '')
                logger.log(level, f"{func.__name__} 返回: {result_str} (耗时: {duration:.3f}秒)")
                return result
            except Exception as e:
                end_time = time.time()
                duration = end_time - start_time
                logger.error(f"{func.__name__} 出错: {e} (耗时: {duration:.3f}秒)", exc_info=True)
                raise
        return wrapper
    return decorator
