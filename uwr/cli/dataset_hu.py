#!/usr/bin/env python3
"""
YAML to Directory Structure Converter

This script reads a YAML configuration file for WCDA/KM2A data and creates
a corresponding directory structure with the appropriate files.
"""

import os
import sys
import yaml
import json
import shutil
from pathlib import Path
import re

import numpy as np 

import click 
import logging

logger = logging.getLogger(__name__)

def detect_detector_type(config):
    """
    Detect whether the configuration is for KM2A or WCDA based on file paths and parameters.
    """
    
    # Check for specific parameters
    if 'KNEbin' in config:
        return 'km2a'
    
    # Default to WCDA if Version is specified
    if 'Version' in config:
        if config['Version'].lower() == 'cod':
            return 'wcda_cod'
        elif config['Version'].lower() == 'mk':
            return 'wcda_mk'
        else:
            return 'wcda'
    
    # Default
    return 'Unknown'


def load_yaml_config(infile_yml):
    """Load YAML configuration file."""
    try:
        with open(infile_yml, 'r') as f:
            config = yaml.safe_load(f)
        
        config["infile_yml"] = infile_yml
        config["detector_type"]=detect_detector_type(config)

        return config
    except Exception as e:
        print(f"Error loading YAML file: {e}")
        sys.exit(1)



def verify_required_files(config, ignore_missing=False):
    """
    Verify that required source files exist.
    Returns list of missing files.
    """

    detector_type=config["detector_type"]

    missing_files = []
    
    # Mapfile is always required
    if 'Mapfile' in config:
        if not os.path.exists(config['Mapfile']):
            missing_files.append(('Mapfile', config['Mapfile']))
    else:
        print("Error: Mapfile not specified in configuration")
        sys.exit(1)
    
    # Response files depend on detector type
    if detector_type == 'km2a':
        if 'Responsefile' in config:
            if not os.path.exists(config['Responsefile']):
                missing_files.append(('Responsefile', config['Responsefile']))
        else:
            print("Error: Responsefile not specified in configuration")
            sys.exit(1)
    else:  # WCDA variants
        found_response = False
        for i in range(1, 10):  # Check for up to 9 response files
            key = f'Responsefile{i}'
            if key in config:
                found_response = True
                if not os.path.exists(config[key]):
                    missing_files.append((key, config[key]))
        
        if not found_response:
            print("Error: No Responsefile entries found in configuration")
            sys.exit(1)
    
    # Handle missing files
    if missing_files and not ignore_missing:
        print("Error: The following required files do not exist:")
        for key, path in missing_files:
            print(f"  - {key}: {path}")
        sys.exit(1)
    
    return missing_files


def calculate_edge_ergest(config):
    """Calculate edge_ergest values based on configuration and detector type."""

    detector_type=config["detector_type"]

    if 'km2a' in detector_type.lower():    
        # Try to use DataErange and DataErangeStep first
        erange = config.get('DataErange', config.get('Erange', []))
        #estep = config.get('DataErangeStep', config.get('Estep', 0.1))
        nbin=config.get('KNEbin')
        edge_ergest=list(10**np.linspace(erange[0],erange[-1],nbin+1,endpoint=True))
    
    else:
        edge_ergest=config["Nhit"]

    return edge_ergest

def create_directory_structure(config, output_dir, copy_files=False, force=False, ignore_missing=False, verbose=logging.INFO):
    """Create directory structure based on the configuration."""
    # Check if the output directory already exists
    if os.path.exists(output_dir) and not force:
        print(f"Error: Output directory '{output_dir}' already exists.")
        sys.exit(1)
    
    # Create output directory
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    # Detect detector type
    detector_type = detect_detector_type(config)


    logger.info(f"Detected detector type: {detector_type}")

    config["detector_type"]=detector_type
    # Verify required files before proceeding
    missing_files = verify_required_files(config, ignore_missing)
    if missing_files and ignore_missing:
        print("Warning: Proceeding despite missing files:")
        for key, path in missing_files:
            print(f"  - {key}: {path}")


    shutil.copy2(config['infile_yml'], os.path.join(output_dir, os.path.basename(config['infile_yml'])))
    
    # Generate config.json file
    edge_ergest = calculate_edge_ergest(config)
    
    # Extract file version numbers for WCDA files
    response_versions = []
    if detector_type.startswith('wcda'):
        for key in config:
            if key.startswith('Responsefile'):
                match = re.search(r'Response_(\d+\.\d+)', config[key])
                if match:
                    response_versions.append(match.group(1))
    
    # Prepare config.json content
    config_json = {
        "type": "dataset_hu",
        "version": 2,
        "edge_ergest": edge_ergest,
        "theta_deg_max": config.get('Zenrange', [0, 50])[1] if isinstance(config.get('Zenrange'), list) and len(config.get('Zenrange', [])) >= 2 else 50,
        "comment": f"Generated from {os.path.basename(config.get('Mapfile', ''))}",
        "detector": detector_type,
        "detector_version": config.get('Version', 'Default'),  # Include Version in config.json

    }
    if detector_type.startswith('wcda_cod'):
        config_json["simu"] = {
            "sample": "crab",
            "area": 4e10
        }
    elif detector_type.startswith('wcda_mk'):
        config_json["simu"] = {
            "sample": "fullsky",
            "area": 4e10
        }
    elif detector_type == 'km2a':
        config_json["simu"] = {
            "sample": "fullsky",
            "area": 3.14159265358979324e10
        }
    
    # Save config.json
    config_json_path = os.path.join(output_dir, 'config.json')
    with open(config_json_path, 'w') as f:
        json.dump(config_json, f, indent=4)
    
    if verbose:
        print(f"Created directory structure in {output_dir}")
        print(f"Generated config.json at {config_json_path}")
    

    # 处理核心文件：Mapfile和Responsefiles
    core_files = [
        ('Mapfile', 'data.root'),
        ('Responsefile', 'response.root'),
        ('Responsefile1', 'response_low_dec.root'),
        ('Responsefile2', 'response_high_dec.root')
    ]
    

    for cfg_key, filename in core_files:
        if cfg_key not in config:
            continue
            
        src = config[cfg_key]
        dst = os.path.join(output_dir, filename)
        
        # 检查源文件是否存在
        if not os.path.exists(src) and not ignore_missing:
            raise FileNotFoundError(f"Required file missing: {src}")
            
        # 复制或创建符号链接
        if copy_files:
            shutil.copy2(src, dst)
            if verbose:
                print(f"Copied {cfg_key}: {src} -> {dst}")
        else:
            if os.path.exists(dst):
                os.remove(dst)
            os.symlink(src, dst)
            if verbose:
                print(f"Created symlink: {dst} -> {src}")
  

    return output_dir



@click.command(name='convert')
@click.argument('infile_yml', type=click.Path(exists=True))
@click.argument('output_dir', type=click.Path())
@click.option('--copy', is_flag=True, help='复制文件而非创建符号链接')
@click.option('--force', '-f', is_flag=True, help='覆盖已存在的数据集')
@click.option('--verbose', '-v', is_flag=True, help='显示详细输出')
@click.option('--ignore-missing', '-i', is_flag=True, help='忽略缺失的文件')
def convert_cmd(infile_yml, output_dir, copy, force, verbose, ignore_missing):
    """从YAML配置生成目录结构"""
    if force:
        shutil.rmtree(output_dir)
    try:
        config = load_yaml_config(infile_yml)
        create_directory_structure(
            config,
            output_dir,
            copy_files=copy,
            force=force,
            ignore_missing=ignore_missing,
            verbose=verbose
        )
        click.secho(f"成功生成数据集: {output_dir}", fg='green')
    except Exception as e:
        click.secho(f"生成失败: {str(e)}", fg='red')
        if verbose:
            import traceback
            traceback.print_exc()
        raise click.Abort()
