# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'uwr'
copyright = '2025, Y. Huang'
author = 'Y. Huang'
release = '2.2.3'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration
extensions = [
    'sphinx.ext.autodoc',      # 核心：自动从 docstrings 生成文档
    'sphinx.ext.autosummary',  # 自动化：生成 API 概览和单独的文档文件
    'sphinx.ext.napoleon',     # 可选：支持 NumPy 和 Google 风格的 docstrings
    'sphinx.ext.viewcode',     # 可选：为代码生成源代码链接
    'sphinx.ext.doctest',      # 可选：运行 docstring 中的测试
    'nbsphinx', # 添加这一行
    'sphinx.ext.intersphinx',# 支持跨项目引用（如引用 Python 标准库）
    'sphinx.ext.mathjax', # 如果你的notebook中有数学公式，建议启用
    'sphinx.ext.todo',         # 可选：支持 todo 待办事项
]


# conf.py

autodoc_default_options = {
    'members': True,          # 自动文档化类的方法和属性
    'undoc-members': False,    # 即使没有 docstring 的成员也文档化
    'private-members': False, # 不文档化以 _ 开头的私有成员
    'special-members': '__init__', # 文档化特殊的成员，例如 __init__ 方法
    'show-inheritance': True, # 显示类的继承关系
    #'inherited-members': True, # 文档化继承的成员 (可能导致大量重复)
}



# autosummary 配置
autosummary_generate = True  # 开启 autosummary 自动生成功能
autosummary_generate_overwrite = True # 如果希望每次都覆盖旧文件，谨慎使用
autosummary_imported_members = True # 也包含从其他模块导入的成员

# 如果你希望 autosummary 生成的 .rst 文件放在一个子目录下，例如 'api'
# 这里的路径是相对于 conf.py 所在的目录
# autosummary 会自动在这个目录下创建每个模块/类的 .rst 文件
autosummary_toctree = 'api'



# conf.py

# ==============================================================================
# nbsphinx 配置
# ==============================================================================

# 控制是否执行 Notebook。如果设置为 'never'，Notebook将不会被执行，只会渲染其内容。
# 这对于只展示结果的文档非常有用，避免每次构建都耗费时间执行。
# 如果设置为 'auto' (默认), 'always', 'force'，则会执行。
#nbsphinx_execute = 'never'
nbsphinx_execute = 'auto'

# 如果 Notebook 执行失败，是否停止构建。
nbsphinx_allow_errors = False # 如果允许 Notebook 执行失败但不中断构建

# 如果你的 Notebook 中有输出是 HTML 格式（例如 plotly 图表），可以设置为 'html'
# nbsphinx_output_dir = 'build'

# 控制 Notebook 中单元格输出的清除。
# 如果设置为 True，构建时会清除 Notebook 的输出。这在 CI/CD 中很有用。
# nbsphinx_allow_html_execute = True # 如果你的 Notebook 依赖于HTML输出

# 是否在渲染Notebook时添加一个链接，允许用户在JupyterLab中打开该Notebook
# nbsphinx_link_target = 'https://colab.research.google.com/github/<YOUR_GITHUB_USER>/<YOUR_REPO>/blob/main/{relative_path}'
# nbsphinx_prolog = r"""
# {% set docname = env.doc2path(env.docname, base=None) %}
# .. only:: html
#
#     .. role:: raw-html(raw)
#         :format: html
#
#     :raw-html:`<a href="https://colab.research.google.com/github/<YOUR_GITHUB_USER>/<YOUR_REPO>/blob/main/docs/{{ docname }}"><img alt="Open In Colab" src="https://colab.research.google.com/assets/colab-badge.svg" style="vertical-align:text-bottom"></a>`
# """





templates_path = ['_templates']
exclude_patterns = []



# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output
html_theme = 'furo'
#html_theme = 'alabaster'
html_static_path = ['_static']


# conf.py

import os
import sys

# 将你的项目根目录（包含 'src' 目录的那个）添加到 sys.path
# 在这个例子中，'src' 目录在 'docs' 目录的上一级
sys.path.insert(0, os.path.abspath('../../src'))