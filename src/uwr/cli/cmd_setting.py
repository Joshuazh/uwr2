import typer
from rich.console import Console
import pathlib
import json
import os

app = typer.Typer(help=_("Manage uwr settings."))
console = Console()

@app.command()
def list_settings():
    """
    List all current settings.
    """
    console.print(_("Listing all settings... (Not yet implemented)"))

@app.command()
def get(setting_name: str):
    """
    Get the value of a specific setting.
    """
    console.print(_("Getting setting: {setting_name} (Not yet implemented)").format(setting_name=setting_name))

@app.command(name="set")
def set_setting(setting_name: str, value: str):
    """
    Set the value of a specific setting.
    """
    if setting_name == "language":
        if value not in ["en", "zh"]:
            console.print(_("错误：语言值无效。请使用 'en' 或 'zh'。"))
            raise typer.Exit(code=1)

        config_path = pathlib.Path.home() / ".config/uwr/settings.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)

        config = {}
        if config_path.exists():
            try:
                with open(config_path, "r") as f:
                    config = json.load(f)
            except json.JSONDecodeError:
                console.print(_("警告：配置文件损坏，将创建一个新的配置文件。"))
                config = {}
        
        config['language'] = value

        try:
            with open(config_path, "w") as f:
                json.dump(config, f, indent=4)
            console.print(_("语言已设置为: {value}").format(value=value))
        except IOError:
            console.print(_("错误：无法写入配置文件。"))
            raise typer.Exit(code=1)
    else:
        console.print(_("错误：不支持的设置项 '{setting_name}'。目前仅支持 'language'。").format(setting_name=setting_name))
        raise typer.Exit(code=1)

if __name__ == "__main__":
    app()
