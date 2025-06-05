# uwr

## IHEP cluster

begin with

```
source ~lasimu/env/uwr 
mkdir /path/to/workdir
pushd /path/to/workdir
ln -s ~lasimu/data_uwr/data .
```


# Installation for Local Development

This project uses `pyproject.toml` for dependency management. The recommended way to install for local development is using `pip` in editable mode within a dedicated conda environment.

1.  **Ensure you have a conda environment named `uwr_dev`.** If not, create one suitable for this project.
2.  **Activate the environment:**
    ```bash
    conda activate uwr_dev
    ```
3.  **Install the package in editable mode:** Navigate to the project root directory (`/home/normal/code/uwr2`) in your terminal and run:
    ```bash
    pip install git+ssh://git@code.ihep.ac.cn:wcda_yao/uwr2.git    # usually
    pip install -e . # dev
    ```
This command installs the package such that changes in the source code are immediately reflected without needing reinstallation.

## 重要提示

本项目依赖于 `ROOT` 软件包。请注意，`ROOT` 需要您手动进行安装。请参考 `ROOT` 的官方文档获取安装指南。


# usage:

import uwr 


# update

new version, 

support torch, numpy, cupy backend
support any 3-d (enregy, ra, dec) function model


# documents

see ./docs/build/html/index.html, open it with browser


env:

uwr2: deploy 

uwr2_dev: development