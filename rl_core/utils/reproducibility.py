import os
import sys
import random
import logging
from datetime import datetime
import numpy as np

class ExperimentTracker:
    """
    Centralized tracker for managing reproducibility in experiments.
    Handles random seeds, versioning, directory creation, and logging.
    """
    
    def __init__(self, config: dict, base_dir: str = "results", exp_name: str = "exp"):
        self.config = config
        self.base_dir = base_dir
        
        # 1. Generate versioned directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.exp_id = f"{exp_name}_{timestamp}"
        self.results_dir = os.path.join(self.base_dir, self.exp_id)
        
        self.plots_dir = os.path.join(self.results_dir, "plots")
        self.tables_dir = os.path.join(self.results_dir, "tables")
        self.logs_dir = os.path.join("logs")
        
        # Create directories
        os.makedirs(self.plots_dir, exist_ok=True)
        os.makedirs(self.tables_dir, exist_ok=True)
        os.makedirs(self.logs_dir, exist_ok=True)
        
        # 2. Setup Logging
        self._setup_logging()
        
        # 3. Set Seeds
        self._set_seeds(self.config.get("global", {}).get("seed", 42))
        
        # 4. Save Config
        self._save_active_config()
        
        logging.info(f"Experiment initialized: {self.exp_id}")
        logging.info(f"Results directory: {self.results_dir}")
        
    def _setup_logging(self):
        """Configure console and file logging."""
        log_file = os.path.join(self.logs_dir, f"{self.exp_id}.log")
        
        # Remove all handlers associated with the root logger object to avoid duplicate logs
        for handler in logging.root.handlers[:]:
            logging.root.removeHandler(handler)
            
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler(sys.stdout)
            ]
        )
        
    def _set_seeds(self, seed: int):
        """Set random seeds globally for reproducibility."""
        random.seed(seed)
        np.random.seed(seed)
        logging.info(f"Fixed random seeds globally: {seed}")
        
    def _save_active_config(self):
        """Save a snapshot of the active configuration."""
        from rl_core.utils.config import save_config
        config_path = os.path.join(self.results_dir, "config.yaml")
        save_config(self.config, config_path)
        logging.info(f"Saved experiment configuration to {config_path}")
        
    def get_plot_path(self, filename: str) -> str:
        """Get absolute path for saving a plot."""
        return os.path.join(self.plots_dir, filename)
        
    def get_table_path(self, filename: str) -> str:
        """Get absolute path for saving a table."""
        return os.path.join(self.tables_dir, filename)
    
    def get_model_path(self, filename: str) -> str:
        """Get absolute path for saving model weights/parameters."""
        return os.path.join(self.results_dir, filename)
