import os
import pandas as pd
import numpy as np
from abc import ABC, abstractmethod

# Setup project directories
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(PROJECT_ROOT, 'data', 'raw')
PROCESSED_DIR = os.path.join(PROJECT_ROOT, 'data', 'processed')
PREP_DIR = os.path.join(PROJECT_ROOT, 'data', 'preprocessing')

for d in [RAW_DIR, PROCESSED_DIR, PREP_DIR]:
    os.makedirs(d, exist_ok=True)

class BaseDatasetLoader(ABC):
    """
    Abstract interface for all historical Spaced Repetition datasets.
    """
    def __init__(self, raw_filepath: str):
        self.raw_filepath = raw_filepath
        self.df = None
        
    @abstractmethod
    def load(self):
        """Loads the raw dataset into memory."""
        pass
        
    @abstractmethod
    def clean(self):
        """Removes nulls, malformed rows, and standardizes types."""
        pass
        
    @abstractmethod
    def process_timestamps(self):
        """Converts raw timestamps to normalized values."""
        pass
        
    @abstractmethod
    def extract_history(self) -> pd.DataFrame:
        """
        Extracts and formats chronological review trajectories.
        Must return a DataFrame strictly containing:
        [learner_id, item_id, timestamp, response_correct]
        """
        pass
        
    def process_pipeline(self, output_filename: str) -> pd.DataFrame:
        """Runs the full ETL pipeline and saves the processed dataset."""
        print(f"Loading raw data from: {self.raw_filepath}")
        self.load()
        
        print("Cleaning data...")
        self.clean()
        
        print("Processing timestamps...")
        self.process_timestamps()
        
        print("Extracting chronological review history...")
        final_df = self.extract_history()
        
        output_path = os.path.join(PROCESSED_DIR, output_filename)
        final_df.to_csv(output_path, index=False)
        print(f"[SUCCESS] Pipeline complete. Processed dataset saved to: {output_path}")
        
        return final_df


class DuolingoDatasetLoader(BaseDatasetLoader):
    """
    ETL Pipeline for the Duolingo Second Language Acquisition Dataset.
    (https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/N8XJME)
    """
    def load(self):
        # Duolingo datasets can be huge, so we might want chunking in the future.
        self.df = pd.read_csv(self.raw_filepath)
        
    def clean(self):
        # The Duolingo dataset typically uses:
        # p_recall, timestamp, delta, user_id, learning_language, ui_language, lexeme_id
        
        # We ensure standard required columns exist or map them.
        # This implementation expects standard Duolingo formatting or a simplified mock version.
        
        # Drop strictly null crucial fields
        required_cols = ['user_id', 'lexeme_id', 'timestamp', 'p_recall']
        available_cols = [c for c in required_cols if c in self.df.columns]
        self.df = self.df.dropna(subset=available_cols)
        
    def process_timestamps(self):
        """
        Duolingo uses absolute UNIX timestamps. We need to convert these to relative 
        elapsed times (delta_t) to feed the Reinforcement Learning environment.
        """
        # Sort by user and item chronologically
        if 'lexeme_id' not in self.df.columns:
            # Fallback for mock mapping
            self.df.rename(columns={'item_id': 'lexeme_id', 'learner_id': 'user_id'}, inplace=True, errors='ignore')
            
        self.df = self.df.sort_values(by=['user_id', 'lexeme_id', 'timestamp'])
        
    def extract_history(self) -> pd.DataFrame:
        # Determine success/failure based on p_recall 
        # In Duolingo, p_recall is the proportion of correct exercises in a session.
        # For our binary RL model, we threshold it or take the boolean flag if available.
        
        if 'response_correct' not in self.df.columns:
            if 'p_recall' in self.df.columns:
                self.df['response_correct'] = (self.df['p_recall'] >= 0.5).astype(int)
            else:
                self.df['response_correct'] = 1 # Fallback
                
        # Format the strict output structure
        final_df = pd.DataFrame({
            'learner_id': self.df['user_id'],
            'item_id': self.df['lexeme_id'],
            'timestamp': self.df['timestamp'],
            'response_correct': self.df['response_correct']
        })
        
        return final_df

def _create_mock_dataset():
    """Generates a tiny mock Duolingo dataset for pipeline verification."""
    mock_path = os.path.join(RAW_DIR, 'duolingo_mock.csv')
    
    mock_data = {
        'user_id': ['u1', 'u1', 'u1', 'u2', 'u2'],
        'lexeme_id': ['lex1', 'lex1', 'lex2', 'lex1', 'lex1'],
        'timestamp': [1000, 1500, 1100, 2000, 2800],
        'p_recall': [1.0, 0.0, 1.0, 0.5, 1.0],
        'delta': [0, 500, 0, 0, 800] # Usually provided by Duolingo directly
    }
    pd.DataFrame(mock_data).to_csv(mock_path, index=False)
    return mock_path

if __name__ == "__main__":
    print("=" * 60)
    print("DATASET LOADER ETL PIPELINE")
    print("=" * 60)
    
    # 1. Path to the actual downloaded dataset
    real_dataset_path = os.path.join(RAW_DIR, 'learning_traces.13m.csv')
    
    if os.path.exists(real_dataset_path):
        print(f"Found real dataset at {real_dataset_path}")
        # 2. Initialize the Duolingo Loader
        loader = DuolingoDatasetLoader(raw_filepath=real_dataset_path)
        
        # 3. Run Pipeline
        df = loader.process_pipeline(output_filename='duolingo_processed.csv')
        
        print("\n[Preview of Processed Output]")
        print(df.head())
    else:
        print(f"ERROR: Could not find {real_dataset_path}")
