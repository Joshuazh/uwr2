# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'uwr'
copyright = '2024, Y. Huang'
author = 'Y. Huang'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

#extensions = []
extensions = [
    "nbsphinx",
    'sphinx.ext.autodoc',
    'sphinx.ext.autosectionlabel',
    'sphinx.ext.autosummary',
    'sphinx.ext.napoleon',
]
latex_engine = 'xelatex'

# latex_elements = {
#     'papersize': 'a4paper',
#     'pointsize': '10pt',
#     }


autosectionlabel_prefix_document = True
numfig = True

# -- Options for Internationalization ----------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-internationalization
language = 'en'
locale_dirs = ['locales/']
gettext_compact = False


templates_path = ['_templates']
exclude_patterns = []



# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

#html_theme = 'alabaster'
html_theme = 'furo'
html_static_path = ['_static']



import sys 
import os 

dir_uwr=os.path.abspath(os.path.dirname(__file__)+"../../../")
print(dir_uwr)
sys.path.append(dir_uwr)
import uwr 
