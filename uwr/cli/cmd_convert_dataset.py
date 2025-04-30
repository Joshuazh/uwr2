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
from pathlib import Path # Added
import re
from typing import Optional # Added

import numpy as np 

# import click # Removed
import typer # Added
import logging

# Configure logger at module level (can be refined)
# Basic configuration, might be overridden by main app's setup
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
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
        # Use logger instead of print
        logger.error(f"Error loading YAML file: {infile_yml}: {e}")
        # Raise an exception instead of exiting directly
        raise ValueError(f"Error loading YAML file: {e}") from e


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
        logger.error("Mapfile not specified in configuration")
        raise ValueError("Mapfile not specified in configuration")
    
    # Response files depend on detector type
    if detector_type == 'km2a':
        if 'Responsefile' in config:
            if not os.path.exists(config['Responsefile']):
                missing_files.append(('Responsefile', config['Responsefile']))
        else:
            logger.error("Responsefile not specified in configuration for km2a")
            raise ValueError("Responsefile not specified for km2a")
    else:  # WCDA variants
        found_response = False
        for i in range(1, 10):  # Check for up to 9 response files
            key = f'Responsefile{i}'
            if key in config:
                found_response = True
                if not os.path.exists(config[key]):
                    missing_files.append((key, config[key]))
        
        if not found_response:
            logger.error("No Responsefile entries found in configuration for WCDA")
            raise ValueError("No Responsefile entries found for WCDA")
    
    # Handle missing files
    if missing_files and not ignore_missing:
        error_msg = "Error: The following required files do not exist:\n"
        for key, path in missing_files:
            error_msg += f"  - {key}: {path}\n"
        logger.error(error_msg)
        raise FileNotFoundError(error_msg)
    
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

def create_directory_structure(config, output_dir, copy_files=False, force=False, ignore_missing=False, verbose=False): # Changed verbose default to False (bool)
    """Create directory structure based on the configuration."""
    output_path = Path(output_dir) # Convert to Path object
    
    if output_path.exists() and not force:
        msg = f"Output directory '{output_path}' already exists. Use --force to overwrite."
        logger.error(msg)
        raise FileExistsError(msg) # Raise specific error
    
    # Remove if forcing overwrite
    if output_path.exists() and force:
         logger.warning(f"Removing existing output directory: {output_path}")
         shutil.rmtree(output_path)

    # Create output directory
    try:
        output_path.mkdir(parents=True, exist_ok=True) # exist_ok handles race condition if created between check and make
    except OSError as e:
         logger.error(f"Failed to create output directory {output_path}: {e}")
         raise # Re-raise error

    # Detect detector type
    detector_type = detect_detector_type(config)
    logger.info(f"Detected detector type: {detector_type}")
    config["detector_type"]=detector_type

    # Verify required files before proceeding
    try:
        missing_files = verify_required_files(config, ignore_missing)
        if missing_files and ignore_missing:
            logger.warning("Proceeding despite missing files:")
            for key, path in missing_files:
                logger.warning(f"  - {key}: {path}")
    except (FileNotFoundError, ValueError) as e:
         logger.error(f"File verification failed: {e}")
         # Clean up created directory? Optional.
         # shutil.rmtree(output_path)
         raise # Re-raise to stop execution

    # Copy original YAML config
    try:
        shutil.copy2(config['infile_yml'], output_path / Path(config['infile_yml']).name)
    except Exception as e:
         logger.warning(f"Could not copy source YAML {config['infile_yml']} to {output_path}: {e}")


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
    config_json_path = output_path / 'config.json'
    try:
        with open(config_json_path, 'w') as f:
            json.dump(config_json, f, indent=4)
        if verbose: # Check boolean flag
            logger.info(f"Generated config.json at {config_json_path}")
    except Exception as e:
         logger.error(f"Failed to write config.json to {config_json_path}: {e}")
         raise # Re-raise error

    if verbose: # Check boolean flag
        logger.info(f"Created directory structure in {output_path}")

    # Process core files: Mapfile and Responsefiles
    core_files = [
        ('Mapfile', 'data.root'),
        ('Responsefile', 'response.root'),
        ('Responsefile1', 'response_low_dec.root'),
        ('Responsefile2', 'response_high_dec.root')
    ]
    
    for cfg_key, filename in core_files:
        if cfg_key not in config:
            continue
            
        src_str = config[cfg_key]
        dst_path = output_path / filename
        
        # Check source file existence (already done in verify, but double check)
        if not os.path.exists(src_str):
            if ignore_missing:
                 logger.warning(f"Skipping link/copy for missing source file (ignored): {src_str}")
                 continue
            else:
                 # This case should ideally be caught by verify_required_files
                 logger.error(f"Required source file missing unexpectedly: {src_str}")
                 raise FileNotFoundError(f"Required source file missing unexpectedly: {src_str}")
        
        # Copy or create symbolic link
        try:
            if copy_files:
                shutil.copy2(src_str, dst_path)
                if verbose:
                    logger.info(f"Copied {cfg_key}: {src_str} -> {dst_path}")
            else:
                # Symlink needs absolute source path for robustness
                src_abs = os.path.abspath(src_str)
                if dst_path.exists() or dst_path.is_symlink(): # Check if exists or is broken link
                    dst_path.unlink() # Remove existing file/link
                os.symlink(src_abs, dst_path)
                if verbose:
                    logger.info(f"Created symlink: {dst_path} -> {src_abs}")
        except Exception as e:
             logger.error(f"Failed to copy/link {cfg_key} from {src_str} to {dst_path}: {e}")
             # Decide if this is fatal or ignorable
             raise # Re-raise for now

    return str(output_path) # Return path as string


def cmd_convert_dataset(
    infile_yml: Path = typer.Argument(..., exists=True, help="输入 YAML 配置文件路径。"),
    output_dir: Path = typer.Argument(..., help="输出目录路径。"),
    copy: bool = typer.Option(False, "--copy", help="复制文件而非创建符号链接。"),
    force: bool = typer.Option(False, "--force", "-f", help="覆盖已存在的数据集。"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="显示详细输出。"), # Kept as bool flag
    ignore_missing: bool = typer.Option(False, "--ignore-missing", "-i", help="忽略缺失的文件。")
    ):
    """从胡世从YAML数据配置文件生成uwr数据集"""
    # Note: force logic is now handled inside create_directory_structure
    # if force:
    #     if output_dir.exists(): # Check existence before removing
    #         logger.warning(f"Force flag set. Removing existing directory: {output_dir}")
    #         shutil.rmtree(output_dir)
            
    # Setup logger level based on verbose flag (optional, if main doesn't handle it)
    log_level = logging.DEBUG if verbose else logging.INFO
    logging.getLogger().setLevel(log_level) # Set root logger level, or specific logger

    try:
        # Pass Path object as string if function expects string
        config = load_yaml_config(str(infile_yml))
        
        # Pass Path object as string if function expects string
        # Pass verbose boolean flag directly
        created_dir = create_directory_structure(
            config,
            str(output_dir),
            copy_files=copy,
            force=force, # Pass force flag
            ignore_missing=ignore_missing,
            verbose=verbose # Pass boolean flag
        )
        # Use typer.secho for styled output
        typer.secho(f"成功生成数据集: {created_dir}", fg=typer.colors.GREEN)
        
    except (ValueError, FileNotFoundError, FileExistsError, OSError) as e:
        # Catch specific errors raised by helper functions
        typer.secho(f"生成失败: {str(e)}", fg=typer.colors.RED, err=True)
        if verbose:
            # Print traceback for debugging if verbose
            import traceback
            traceback.print_exc()
        raise typer.Abort() # Exit with non-zero status
    except Exception as e:
        # Catch any other unexpected errors
        typer.secho(f"发生意外错误: {str(e)}", fg=typer.colors.RED, err=True)
        if verbose:
            import traceback
            traceback.print_exc()
        raise typer.Abort()


