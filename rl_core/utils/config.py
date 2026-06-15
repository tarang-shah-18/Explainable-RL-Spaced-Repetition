import yaml
import os

def load_config(config_path: str = "configs/default.yaml") -> dict:
    """
    Load a YAML configuration file.
    
    Args:
        config_path: Path to the YAML configuration file.
        
    Returns:
        dict: Parsed configuration dictionary.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
        
    return config

def save_config(config: dict, save_path: str):
    """
    Save a configuration dictionary to a YAML file.
    
    Args:
        config: Configuration dictionary to save.
        save_path: Destination path for the YAML file.
    """
    with open(save_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False)
