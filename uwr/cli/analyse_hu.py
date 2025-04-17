from rich import columns, panel, table, traceback
import rich_click as click
from rich.console import Console
from rich.panel import Panel
from rich.columns import Columns
from rich.text import Text
from rich import inspect
from datetime import datetime
from rich.progress import (
    Progress, 
    SpinnerColumn,
    TextColumn,
    BarColumn,
    TimeRemainingColumn
)
from rich.logging import RichHandler

import logging

import sys
import time
import os
import yaml
import json

import uwr 
from uwr.interface import convert_hu


@click.command(name='analyse')
@click.argument('infile_model', type=click.Path(exists=True))
@click.argument('infile_data', type=click.Path(exists=True))
@click.argument('outdir', type=click.Path())
@click.option('--dataset_wcda', type=click.Path(), 
    help="WCDA数据集路径（可选）",
    default="")
@click.option('--dataset_km2a', type=click.Path(),
    help="KM2A数据集路径（可选）",
    default="") 
@click.option('--force_transform', is_flag=True,help="根据配置文件生成数据集") 
@click.option('--force_overwrite', default=False,
    is_flag=True)
@click.option('--verbose', default='info',
    type=click.Choice(['debug', 'info', 'warning', 'error']),
    help='日志详细级别')
def analyse_cmd(infile_model, infile_data, outdir, dataset_wcda, dataset_km2a, force_transform,force_overwrite,verbose):
    try:
        # 配置rich-click
        click.rich_click.USE_RICH_MARKUP = True
        click.rich_click.SHOW_METAVARS_COLUMN = False
        click.rich_click.OPTION_GROUPS = {
            "analyse_cmd": [
                {"name": "核心参数", "options": ["infile_model", "infile_data", "outdir"]},
                {"name": "数据集选项", "options": ["--dataset_wcda", "--dataset_km2a"]},
                {"name": "高级选项", "options": ["--force_transform", "--force_overwrite","--verbose"]}
            ]
        }

        verbose=getattr(logging, verbose.upper())
        # 配置增强型日志系统
        
        logger = logging.getLogger(__name__)
        
        #console = Console( width=120)
        console = Console( )
        # 控制台日志配置 (Rich格式)
        rich_handler = RichHandler(
            console=console,
            show_time=True,
            show_level=True,
            show_path=False,
            markup=True,
            log_time_format="[%Y-%m-%d %H:%M:%S]",
            keywords=["[red]", "[green]", "[yellow]"]
        )
        rich_handler.setFormatter(logging.Formatter(fmt="%(message)s"))
        logger.addHandler(rich_handler)
        

        # 参数校验
        if os.path.exists(outdir):
            if force_overwrite:
                import shutil  
                shutil.rmtree(outdir)
            else:
                error_panel = Panel(
                    Columns([
                        Text("⛔ 目录冲突", style="bold red"),
                        Text(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", style="dim"),
                        Text(f"路径: [link file://{outdir}]{outdir}[/]", style="cyan")
                    ]),
                    title="[bold red]参数校验错误[/bold red]",
                    subtitle="请指定新的输出目录或使用 --force_overwrite 覆盖",
                    style="red on black",
                    border_style="bright_red",
                    width=80
                )
                console.print(error_panel, soft_wrap=True)
                raise click.Abort()
            
        os.mkdir(outdir)

        # 文件日志配置 (标准格式)
        file_handler = logging.FileHandler(f"{outdir}/analysis.log")
        file_handler.setFormatter(logging.Formatter(
            fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        ))
        logger.addHandler(file_handler)
        
        # 设置日志级别
        logger.setLevel(verbose)
        

        if not force_transform and (not dataset_wcda and not dataset_km2a):
            from rich.table import Table
            error_table = Table(title="参数校验失败", style="red", box="rounded")
            error_table.add_column("项目", style="cyan")
            error_table.add_column("详情", style="white")
            
            error_table.add_row("错误时间", datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
            error_table.add_row("错误类型", "参数不足")
            error_table.add_row("解决方案", "必须指定以下参数之一：")
            error_table.add_row("", "• [cyan]--dataset_wcda[/cyan]")
            error_table.add_row("", "• [cyan]--dataset_km2a[/cyan]")
            error_table.add_row("或使用", "[magenta]--force_transform[/magenta] 生成新数据集")
            
            console.print(Panel(
                error_table,
                title="[bold red]参数校验失败[/bold red]",
                subtitle="请检查输入参数",
                style="red",
                border_style="bright_red",
                width=90,
                
            ),soft_wrap=True)
            raise click.Abort()
            
        if force_transform and (dataset_wcda or dataset_km2a):
            conflict_content = Columns([
                Panel(
                    "[bold]选项 1[/]\n使用现有数据集\n[dim]不添加 --force_transform[/]",
                    style="cyan",
                    width=30
                ),
                Panel(
                    "[bold]选项 2[/]\n生成新数据集\n[dim]单独使用 --force_transform[/]",
                    style="magenta",
                    width=30
                )
            ])

            console.print(Panel(
                conflict_content,
                title="[bold red]参数冲突[/bold red]",
                subtitle="检测到互斥参数",
                style="red on black",
                border_style="bright_red",
                width=80,
            
            ),soft_wrap=True)
            raise click.Abort()

        if force_transform:
            from . import cmd_convert
            path_wcda = os.path.join(outdir, "data_wcda")
            path_km2a = os.path.join(outdir, "data_km2a")

            config_data = cmd_convert.load_yaml_config(infile_data)
            path_root = config_data["WorkDir"]
            infile_yml_wcda = config_data["DataConfig"]["WCDA"]
            infile_yml_km2a = config_data["DataConfig"]["KM2A"]   
            infile_yml_wcda = os.path.join(path_root, infile_yml_wcda)
            infile_yml_km2a = os.path.join(path_root, infile_yml_km2a)

            temp = cmd_convert.load_yaml_config(infile_yml_wcda)
            cmd_convert.create_directory_structure(
                temp,
                path_wcda,
                copy_files=False,
                force=False,
                ignore_missing=False,
                verbose=verbose
            )
            temp = cmd_convert.load_yaml_config(infile_yml_km2a)
            cmd_convert.create_directory_structure(
                temp,
                path_km2a,
                copy_files=False,
                force=False,
                ignore_missing=False,
                verbose=verbose
            )
            success_msg = Text()
            success_msg.append("✔ 成功生成数据集:", style="bold green")
            success_msg.append(f"\nWCDA: [link file://{path_wcda}]{path_wcda}[/]", style="cyan")
            success_msg.append(f"\nKM2A: [link file://{path_km2a}]{path_km2a}[/]", style="cyan")
            
            console.print(Panel(
                success_msg,
                title="操作成功",
                style="green on black",
                border_style="bright_green",
                width=80,
            ),soft_wrap=True)


            # 初始化配置和数据
            dataset_wcda=path_wcda
            dataset_km2a=path_km2a


        config_data = yaml.load(open(infile_data), Loader=yaml.FullLoader)    
        con_data = convert_hu.config_data(config_data, dataset_wcda, dataset_km2a)
        
        # 准备数据
        data_wcda = con_data.data_wcda
        data_km2a = con_data.data_km2a

        if infile_model.endswith(".yml") or infile_model.endswith(".yaml"):
            config_model = yaml.load(open(infile_model), Loader=yaml.FullLoader)
            con_model = convert_hu.config_model(config_model)

            # 构建模型
            model_diff = con_model.pop_diff()
            model_source = con_model.pop_src()

            if model_diff is None:
                model=model_source
            elif model_source is None:
                model=model_diff+0
            else:
                model = model_diff + model_source
        elif infile_model.endswith(".json"):
            model=uwr.load(infile_model)
            
            
        # 设置输出目录
        outdir = outdir or con_data.workdir

        # 分析流程 - 使用单一进度条管理
        
    
        #logger.info(f"found task {con_data.task}")

        # 创建统一的进度条实例
        result={}
        with Progress(
            SpinnerColumn(),
            TextColumn("[bold cyan]{task.description}"),
            BarColumn(),
            TimeRemainingColumn(),
            expand=True
        ) as progress:
            # 按顺序执行任务

            for task_name in con_data.task:
                if not con_data.task[task_name]:
                    continue
                    
                # 创建主任务进度条
                main_task = progress.add_task(f"[bold]Processing {task_name}", total=100)
                    

                # 执行具体任务
                #if con_data.task["fitting"]:
                if task_name=="fitting":   
                    # 原有fitting逻辑
                    if (data_wcda is not None) and (data_km2a is not None):
                        model, _ = convert_hu.tasks.fit((model, data_wcda), (model, data_km2a), outpre=outdir+"/fitting")
                    elif data_wcda is not None:
                        model, = convert_hu.tasks.fit((model, data_wcda), outpre=outdir+"/fitting_wcda")
                    elif data_km2a is not None:
                        model, = convert_hu.tasks.fit((model, data_km2a), outpre=outdir+"/fitting_km2a")
                    
                elif task_name == "fluxpoint":
                    result["fluxpoint"] ={}
                    # 原有fluxpoint逻辑
                    names=[item.name for item in model._elements]
                    nmodel=len(names)
                    
                    if (data_wcda is not None) and (data_km2a is not None):
                        nmodel*=2

                    if data_wcda is not None:
                        temp={}
                        for i,flux in enumerate(convert_hu.tasks.fit_flux(model, data_wcda,outpre=outdir+"/fluxpoint_wcda")):
                            temp[names[i]] = flux
                            progress.update(main_task, advance=(i+1)/nmodel*100)

                        result["fluxpoint"]["wcda"] = temp

                    
                    if data_km2a is not None:
                        temp={}
                        for i,flux in enumerate(convert_hu.tasks.fit_flux(model, data_km2a,outpre=outdir+"/fluxpoint_km2a")):
                            temp[names[i]] = flux
                            progress.update(main_task, advance=(i+1)/nmodel*100)

                        result["fluxpoint"]["km2a"] = temp


                elif task_name == "ts_src":
                    result["ts_src"] ={}
                    # 原有fluxpoint逻辑
                    names=[item.name for item in model._elements]
                    nmodel=len(names)
                    if (data_wcda is not None) and (data_km2a is not None):
                        nmodel*=2
                    
                    if data_wcda is not None:
                        temp={}
                        for i,flux in enumerate(convert_hu.tasks.ts_src(model, data_wcda,outpre=outdir+"/ts_src_wcda")):
                            temp[names[i]] = flux
                            progress.update(main_task, advance=(i+1)/nmodel*100)

                        result["ts_src"]["wcda"] = temp

                    
                    if data_km2a is not None:
                        temp={}
                        for i,flux in enumerate(convert_hu.tasks.ts_src(model, data_km2a,outpre=outdir+"/ts_src_km2a")):
                            temp[names[i]] = flux
                            progress.update(main_task, advance=(i+1)/nmodel*100)

                        result["ts_src"]["km2a"] = temp



                elif task_name == "ts_bin":
                    result["ts_bin"] ={}
                    # 原有fluxpoint逻辑
                    names=[item.name for item in model._elements]
                    nmodel=len(names)
                    if (data_wcda is not None) and (data_km2a is not None):
                        nmodel*=2
                    
                    if data_wcda is not None:
                        temp={}
                        for i,flux in enumerate(convert_hu.tasks.ts_bin(model, data_wcda,outpre=outdir+"/ts_bin_wcda")):
                            temp[names[i]] = flux
                            progress.update(main_task, advance=(i+1)/nmodel*100)

                        result["ts_bin"]["wcda"] = temp

                    
                    if data_km2a is not None:
                        temp={}
                        for i,flux in enumerate(convert_hu.tasks.ts_bin(model, data_km2a,outpre=outdir+"/ts_bin_km2a")):
                            temp[names[i]] = flux
                            progress.update(main_task, advance=(i+1)/nmodel*100)

                        result["ts_bin"]["km2a"] = temp


                elif task_name == "fluxul":
                    result["fluxul"] ={}
                    # 原有fluxpoint逻辑
                    names=[item.name for item in model._elements]
                    nmodel=len(names)
                    if (data_wcda is not None) and (data_km2a is not None):
                        nmodel*=2
                    
                    if data_wcda is not None:
                        temp={}
                        for i,flux in enumerate(convert_hu.tasks.fluxul(model, data_wcda,outpre=outdir+"/fluxul_wcda")):
                            temp[names[i]] = flux
                            progress.update(main_task, advance=(i+1)/nmodel*100)

                        result["fluxul"]["wcda"] = temp

                    
                    if data_km2a is not None:
                        temp={}
                        for i,flux in enumerate(convert_hu.tasks.fluxul(model, data_km2a,outpre=outdir+"/fluxul_km2a")):
                            temp[names[i]] = flux
                            progress.update(main_task, advance=(i+1)/nmodel*100)

                        result["fluxul"]["km2a"] = temp


                # 更新进度完成状态
                progress.update(main_task, completed=100)

        with open(os.path.join(outdir, "result.json"), "w") as f:
            json.dump(result, f, indent=4)


    except Exception as e:
        error_panel = Panel(
            Text.from_markup(f"[bold red]⚠ 分析失败:[/] {str(e)}"),
            title=f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            subtitle="错误详情",
            style="red on black",
            border_style="bright_red"
        )
        console.print(error_panel,soft_wrap=True)
        
        #if verbose == logging.DEBUG:
        if True:
            import traceback
            from rich.syntax import Syntax
            tb = traceback.format_exc()
            console.print(Panel(
                Syntax(tb, "python", theme="monokai", line_numbers=True),
                title="调试回溯",
                style="yellow",
            ),soft_wrap=True)
        raise click.Abort()
