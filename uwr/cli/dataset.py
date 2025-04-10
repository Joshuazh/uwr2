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
import argparse
from pathlib import Path
import re

import click 

def parse_arguments():
    """Parse command line arguments for dataset conversion utility.
    
    This function sets up and parses command line arguments for converting YAML dataset
    configurations into directory structures. It handles the following arguments:
    - infile_yml: Path to input YAML configuration file
    - output_dir: Path to output directory for dataset structure
    - --copy: Copy files instead of creating symlinks
    - --force: Overwrite existing output directory
    - --verbose: Enable verbose logging output
    - --ignore-missing: Skip missing source files (not recommended)
    
    Returns:
        argparse.Namespace: Parsed command line arguments
    """
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Convert YAML config to directory structure')
    parser.add_argument('infile_yml', type=str, help='Path to the YAML configuration file')
    parser.add_argument('output_dir', type=str, help='Path to the output directory')
    parser.add_argument('--copy', action='store_true', help='Copy files instead of creating symlinks to original files')
    parser.add_argument('--force', '-f', action='store_true', help='Overwrite the output directory if it exists')
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    parser.add_argument('--ignore-missing', '-i', action='store_true', help='Ignore missing source files (not recommended)')
    return parser.parse_args()


def load_yaml_config(infile_yml):
    """Load YAML configuration file."""
    try:
        with open(infile_yml, 'r') as f:
            config = yaml.safe_load(f)
        
        config["infile_yml"] = infile_yml
        return config
    except Exception as e:
        print(f"Error loading YAML file: {e}")
        sys.exit(1)


def detect_detector_type(config):
    """
    Detect whether the configuration is for KM2A or WCDA based on file paths and parameters.
    """
    # Check for specific files in paths
    mapfile = config.get('Mapfile', '')
    if '/KM2A/' in mapfile:
        return 'KM2A'
    elif '/WCDA/' in mapfile:
        # Check for WCDA subtype (Cod or Mk)
        if '/Cod/' in mapfile:
            return 'WCDA-Cod'
        elif '/Mk/' in mapfile:
            return 'WCDA-Mk'
        else:
            return 'WCDA'
    
    # Check for specific parameters
    if 'KNEbin' in config:
        return 'KM2A'
    
    # Default to WCDA if Version is specified
    if 'Version' in config:
        if config['Version'].lower() == 'cod':
            return 'WCDA-Cod'
        elif config['Version'].lower() == 'mk':
            return 'WCDA-Mk'
        else:
            return 'WCDA'
    
    # Default
    return 'Unknown'


def verify_required_files(config, detector_type, ignore_missing=False):
    """
    Verify that required source files exist.
    Returns list of missing files.
    """
    missing_files = []
    
    # Mapfile is always required
    if 'Mapfile' in config:
        if not os.path.exists(config['Mapfile']):
            missing_files.append(('Mapfile', config['Mapfile']))
    else:
        print("Error: Mapfile not specified in configuration")
        sys.exit(1)
    
    # Response files depend on detector type
    if detector_type == 'KM2A':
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


def get_nhit_values(config, detector_type):
    """Get Nhit values based on detector type."""
    if 'Nhit' in config and config['Nhit']:
        return config['Nhit']
    
    # Default values based on detector type
    if detector_type == 'KM2A':
        return []
    elif detector_type.startswith('WCDA-Cod'):
        return [30, 60, 100, 200, 300, 500, 800, 2000]
    elif detector_type.startswith('WCDA-Mk'):
        return [60, 100, 200, 300, 500, 800, 2000]
    else:
        return []


def calculate_edge_ergest(config, detector_type):
    """Calculate edge_ergest values based on configuration and detector type."""
    # Try to use DataErange and DataErangeStep first
    erange = config.get('DataErange', config.get('Erange', []))
    estep = config.get('DataErangeStep', config.get('Estep', 0.1))
    
    # If we have valid range and step, calculate the values
    if isinstance(erange, list) and len(erange) == 2 and estep > 0:
        start, end = erange
        edge_ergest = []
        current = start
        while current <= end:
            edge_val = 10**current
            edge_ergest.append(int(edge_val) if edge_val >= 100 else edge_val)
            current += estep
        return edge_ergest
    
    # Use Nhit values if available and appropriate for the detector type
    nhit_values = get_nhit_values(config, detector_type)
    if nhit_values:
        return nhit_values
    
    # Default values based on detector type
    if detector_type == 'KM2A':
        return [3.98, 6.31, 10.0, 15.85, 25.12, 39.81, 63.1, 100, 158, 251, 398, 630, 1000, 1585]
    elif detector_type.startswith('WCDA-Cod'):
        return [30, 60, 100, 200, 300, 500, 800, 2000]
    elif detector_type.startswith('WCDA-Mk'):
        return [60, 100, 200, 300, 500, 800, 2000]
    else:
        return [30, 60, 100, 200, 300, 500, 800, 2000]  # Generic default


def create_directory_structure(config, output_dir, copy_files=False, force=False, ignore_missing=False, verbose=False):
    """Create directory structure based on the configuration."""
    # Check if the output directory already exists
    if os.path.exists(output_dir) and not force:
        print(f"Error: Output directory '{output_dir}' already exists. Use --force to overwrite.")
        sys.exit(1)
    
    # Create output directory
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    # Detect detector type
    detector_type = detect_detector_type(config)
    if verbose:
        print(f"Detected detector type: {detector_type}")

    # Verify required files before proceeding
    missing_files = verify_required_files(config, detector_type, ignore_missing)
    if missing_files and ignore_missing:
        print("Warning: Proceeding despite missing files:")
        for key, path in missing_files:
            print(f"  - {key}: {path}")


    shutil.copy2(config['infile_yml'], os.path.join(output_dir, os.path.basename(config['infile_yml'])))
    
    # Generate config.json file
    edge_ergest = calculate_edge_ergest(config, detector_type)
    
    # Extract file version numbers for WCDA files
    response_versions = []
    if detector_type.startswith('WCDA'):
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
        "simu": {
            "sample": "crab",
            "area": 40000000000
        }
    }
    
    # Add specific detector info
    if detector_type.startswith('WCDA') and response_versions:
        config_json["wcda_versions"] = response_versions
    
    # Save config.json
    config_json_path = os.path.join(output_dir, 'config.json')
    with open(config_json_path, 'w') as f:
        json.dump(config_json, f, indent=4)
    
    if verbose:
        print(f"Created directory structure in {output_dir}")
        print(f"Saved metadata to {meta_file}")
        print(f"Generated config.json at {config_json_path}")
    
    # Define file mappings for original source files to destination files
    file_mapping = {}
    
    # Handle different file mapping patterns based on detector type
    if detector_type == 'KM2A':
        file_mapping = {
            'Mapfile': os.path.join(path_raw, 'datamap.root'),
            'Responsefile': os.path.join(path_raw, 'response.root'),
            'Simufile': os.path.join(path_raw, 'simu.root')
        }
    else:  # For WCDA-Cod, WCDA-Mk, or Unknown
        # Handle multiple response and simu files
        for i in range(1, 10):  # Support up to 9 files
            resp_key = f'Responsefile{i}'
            simu_key = f'Simufile{i}'
            
            if resp_key in config:
                # Extract version from filename if possible
                version_match = re.search(r'Response_(\d+\.\d+)', config[resp_key])
                version = version_match.group(1) if version_match else f"{i}"

            if simu_key in config:
                version_match = re.search(r'(\d+\.\d+)', config[simu_key])
                version = version_match.group(1) if version_match else f"{i}"

        
        # Always include the Mapfile
        file_mapping['Mapfile'] = os.path.join(output_dir, 'datamap.root')
    
    # First, copy or link the original files to their destinations
    created_files = []  # Track files that were created
    for key, dest_path in file_mapping.items():
        if key in config and config[key]:
            src_path = config[key]
            # Skip files we've already verified don't exist
            if (key, src_path) in missing_files:
                continue
                
            if os.path.exists(src_path):
                if copy_files:
                    if verbose:
                        print(f"Copying {src_path} to {dest_path}")
                    shutil.copy2(src_path, dest_path)
                else:
                    if verbose:
                        print(f"Creating symlink from {src_path} to {dest_path}")
                    # Remove destination if it already exists
                    if os.path.exists(dest_path):
                        os.remove(dest_path)
                    os.symlink(src_path, dest_path)
                created_files.append(dest_path)
            elif not ignore_missing:
                # This should never be reached due to earlier verification
                print(f"Error: Source file {src_path} does not exist!")
                sys.exit(1)
    
    # Now create the date.root symlink to point to the local datamap.root file
    if 'Mapfile' in config and config['Mapfile'] and ('Mapfile', config['Mapfile']) not in missing_files:
        data_root_path = os.path.join(output_dir, 'data.root')
        period_file = next((v for k,v in config.items() if 'Period' in k), 'period_data.root')
        os.symlink(os.path.basename(period_file), data_root_path)
        
        #rel_path = os.path.relpath( config['Mapfile'], os.path.dirname(data_root_path))
        
        if verbose:
            print(f"Creating local symlink data.root -> {config['Mapfile']}")
            
        if os.path.exists(data_root_path):
            os.remove(data_root_path)
        os.symlink(config['Mapfile'], data_root_path)
        created_files.append(data_root_path)
    
    # Create additional convenient symlinks in the output directory
    created_additional_links = create_additional_symlinks(output_dir, created_files, detector_type, verbose)
    
    return output_dir


def create_additional_symlinks(output_dir, created_files, detector_type, verbose=False):
    """
    Create additional symlinks in the output directory for convenient access
    """
    links_created = []
    
    
    # Create response symlinks (one or more depending on detector type)
    response_files = [f for f in created_files if 'response' in os.path.basename(f).lower()]
    
    if detector_type == 'KM2A' and response_files:
        # For KM2A, create a simple 'response' symlink
        response_link_path = os.path.join(output_dir, 'response')
        rel_path = os.path.relpath(response_files[0], output_dir)
        if os.path.exists(response_link_path):
            os.remove(response_link_path)
        os.symlink(rel_path, response_link_path)
        if verbose:
            print(f"Creating convenience symlink: response -> {rel_path}")
        links_created.append(response_link_path)
    
    elif detector_type.startswith('WCDA') and response_files:
        # For WCDA, create multiple response symlinks if needed
        for idx, resp_file in enumerate(response_files):
            # Extract version from filename if possible
            basename = os.path.basename(resp_file)
            version_match = re.search(r'response_(\d+\.\d+).root', basename.lower())
            suffix = f"_{version_match.group(1)}" if version_match else f"_{idx+1}"
            
            response_link_path = os.path.join(output_dir, f'response{suffix}')
            rel_path = os.path.relpath(resp_file, output_dir)
            if os.path.exists(response_link_path):
                os.remove(response_link_path)
            os.symlink(rel_path, response_link_path)
            if verbose:
                print(f"Creating convenience symlink: response{suffix} -> {rel_path}")
            links_created.append(response_link_path)
    
    return links_created


    """从YAML配置生成目录结构"""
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
        click.secho(f"成功生成目录结构: {output_dir}", fg='green')
    except Exception as e:
        click.secho(f"生成失败: {str(e)}", fg='red')
        if verbose:
            import traceback
            traceback.print_exc()
        raise click.Abort()
    print("Directory structure:")
    for root, dirs, files in os.walk(output_dir):
        level = root.replace(output_dir, '').count(os.sep)
        indent = ' ' * 4 * level
        print(f"{indent}{os.path.basename(root)}/")
        sub_indent = ' ' * 4 * (level + 1)
        for file in files:
            print(f"{sub_indent}{file}")
        
        # Show symlinks with their targets
        for name in files:
            path = os.path.join(root, name)
            if os.path.islink(path):
                target = os.readlink(path)
                print(f"{sub_indent}{name} -> {target}")


@click.command(name='convert')
@click.argument('infile_yml', type=click.Path(exists=True))
@click.argument('output_dir', type=click.Path())
@click.option('--copy', is_flag=True, help='复制文件而非创建符号链接')
@click.option('--force', '-f', is_flag=True, help='覆盖已存在的目录')
@click.option('--verbose', '-v', is_flag=True, help='显示详细输出')
@click.option('--ignore-missing', '-i', is_flag=True, help='忽略缺失的文件')
def convert_cmd(infile_yml, output_dir, copy, force, verbose, ignore_missing):
    """从YAML配置生成目录结构"""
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
        click.secho(f"成功生成目录结构: {output_dir}", fg='green')
    except Exception as e:
        click.secho(f"生成失败: {str(e)}", fg='red')
        if verbose:
            import traceback
            traceback.print_exc()
        raise click.Abort()

if __name__ == "__main__":
    convert_cmd()
