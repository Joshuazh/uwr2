import typer
from pathlib import Path
import logging
import yaml
import json
import traceback

from .. import models 
from ..routine.io import load_models_from_paths # Assuming this function loads data


logger = logging.getLogger(__name__)

def cmd_convert_model(
    infile_yml: Path = typer.Argument(..., exists=True, help="输入 YAML/YML 模型文件路径。"),
    outfile_json: Path = typer.Argument(None, help="输出 JSON 文件路径。如果未提供，则默认为输入文件同名但扩展名为 .json。"),
    force: bool = typer.Option(False, "--force", "-f", help="覆盖已存在的输出 JSON 文件。"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="显示详细输出。")
):
    """将 YAML/YML 模型文件转换为 JSON 文件。"""
    log_level = logging.DEBUG if verbose else logging.INFO
    logging.getLogger().setLevel(log_level) # Set root logger level

    # If outfile_json is not provided, derive it from infile_yml
    if outfile_json is None:
        outfile_json = infile_yml.with_suffix(".json")
        if verbose:
            logger.info(f"未指定输出文件，将使用默认路径: {outfile_json}")

    if outfile_json.exists() and not force:
        typer.secho(f"错误: 输出文件 '{outfile_json}' 已存在。使用 --force 覆盖。", fg=typer.colors.RED, err=True)
        raise typer.Abort()

    try:
       
        mods = load_models_from_paths([infile_yml])
        # If load_models_from_paths returns a list/dict keyed by path, extract the data
        # Example: data = loaded_data.get(str(infile_yml)) or data = loaded_data[0] if it returns a list
        # For simplicity, assuming it returns the direct content of the single file if one path is given
        # If it returns a complex structure, you might need to adapt the extraction logic.
        # Let's assume for now it returns the data directly for a single file input.
        # If it returns a dictionary like {path: data}, use:
        # data = loaded_data.get(infile_yml.resolve()) # Use resolved path if keys are absolute
        # Or simply if only one file is processed:

        assert len(mods) == 1, "Expected exactly one model to be loaded."
        model=mods[0]
        

        if verbose:
            logger.info(f"成功加载 YAML 文件: {infile_yml} 使用 load_models_from_paths")

        # Ensure parent directory exists for output file
        outfile_json.parent.mkdir(parents=True, exist_ok=True)

        # Write JSON data
        models.save(outfile_json,model)
        if verbose:
                logger.info(f"成功将数据写入 JSON 文件: {outfile_json}")

        typer.secho(f"成功将 {infile_yml} 转换为 {outfile_json}", fg=typer.colors.GREEN)

    # Keep existing error handling, but you might need to adjust
    # based on exceptions raised by load_models_from_paths
    except yaml.YAMLError as e: # Keep this if load_models_from_paths might raise it indirectly
        typer.secho(f"YAML 文件解析错误: {infile_yml}: {e}", fg=typer.colors.RED, err=True)
        raise typer.Abort()
    except IOError as e:
        typer.secho(f"文件操作错误: {e}", fg=typer.colors.RED, err=True)
        raise typer.Abort()
    except Exception as e:
        # Catch potential errors from load_models_from_paths as well
        typer.secho(f"发生意外错误: {str(e)}", fg=typer.colors.RED, err=True)
        if verbose:
            traceback.print_exc()
        raise typer.Abort()
