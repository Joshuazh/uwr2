import typer
from rich.console import Console
from rich.table import Table

from uwr.models.predefined import predefined_models

console = Console()

def cmd_list_models():
    """列出所有预定义的模型。"""
    table = Table(title="预定义的模型")
    table.add_column("模型名称", style="cyan", no_wrap=True)
    table.add_column("描述", style="magenta")

    for model_cls in predefined_models:
        doc = model_cls.__doc__ or "无描述"
        # Extract the first line of the docstring if it exists
        first_line_doc = doc.strip().split('\n')[0]
        table.add_row(model_cls.__name__, first_line_doc)

    console.print(table)

if __name__ == '__main__':
    typer.run(cmd_list_models)
