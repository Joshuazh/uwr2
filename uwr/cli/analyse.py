import click
import logging
import sys
import os
from uwr.experimental import task

@click.command(name='analyse')
@click.argument('infile_data', type=click.Path(exists=True))
@click.argument('infile_model', type=click.Path(exists=True))
@click.option('--outdir', type=click.Path(), 
    help='输出目录，默认使用配置文件中的Workdir')
@click.option('--verbose', default='info',
    type=click.Choice(['debug', 'info', 'warning', 'error']),
    help='日志详细级别')
def analyse_cmd(infile_data, infile_model, outdir, verbose):
    # 配置日志
    logger = logging.getLogger("uwr")
    logger.setLevel(verbose.upper())
    if logger.hasHandlers():
        logger.handlers.clear()
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)


    try:
        config_data = task.load_config(infile_data)
        config_model = task.load_config(infile_model)
        task.analyse(
            config_model=config_model,
            config_data=config_data,
            outdir=outdir
        )
        click.secho("分析完成", fg='green')
    except Exception as e:
        click.secho(f"分析失败: {str(e)}", fg='red')
        if verbose == 'debug':
            import traceback
            traceback.print_exc()
        raise click.Abort()
