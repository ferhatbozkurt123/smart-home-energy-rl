import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging
from sklearn.preprocessing import StandardScaler
from config import Config
from pathlib import Path
from datetime import datetime

class DataProcessor:
    """Class for processing energy management data."""
    
    def __init__(self, config: Config, logger: Optional[logging.Logger] = None):
        """
        Initialize the DataProcessor.
        
        Args:
            config: Configuration object containing data processing settings
            logger: Optional logger instance for logging
        """
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        self.scaler = StandardScaler()
        self.data_dir = Path(config.DATA_DIR)
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def preprocess_data(
        self,
        data: pd.DataFrame,
        features: List[str],
        target: Optional[str] = None
    ) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
        """Preprocess the data by handling missing values and scaling features."""
        try:
            # Handle missing values
            data = self._handle_missing_values(data)
            
            # Scale features
            scaled_features = self.scaler.fit_transform(data[features])
            data[features] = scaled_features
            
            # Separate target if provided
            target_data = None
            if target and target in data.columns:
                target_data = data[target]
                data = data.drop(columns=[target])
            
            self.logger.info("Data preprocessing completed successfully")
            return data, target_data
            
        except Exception as e:
            self.logger.error(f"Error preprocessing data: {str(e)}")
            raise
    
    def _handle_missing_values(self, data: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values in the data."""
        try:
            # Check for missing values
            missing_values = data.isnull().sum()
            if missing_values.any():
                self.logger.warning(f"Found missing values:\n{missing_values[missing_values > 0]}")
                
                # Fill missing values with appropriate methods
                for column in data.columns:
                    if data[column].dtype in [np.float64, np.int64]:
                        # Fill numerical columns with median
                        data[column] = data[column].fillna(data[column].median())
                    else:
                        # Fill categorical columns with mode
                        data[column] = data[column].fillna(data[column].mode()[0])
            
            return data
            
        except Exception as e:
            self.logger.error(f"Error handling missing values: {str(e)}")
            raise
    
    def calculate_statistics(
        self,
        data: pd.DataFrame,
        metrics: List[str] = ['reward', 'cost', 'comfort', 'efficiency']
    ) -> Dict[str, Dict[str, float]]:
        """Calculate statistics for specified metrics."""
        try:
            statistics = {}
            
            for metric in metrics:
                if metric in data.columns:
                    statistics[metric] = {
                        'mean': data[metric].mean(),
                        'std': data[metric].std(),
                        'min': data[metric].min(),
                        'max': data[metric].max(),
                        'median': data[metric].median()
                    }
            
            self.logger.info("Statistics calculation completed successfully")
            return statistics
            
        except Exception as e:
            self.logger.error(f"Error calculating statistics: {str(e)}")
            raise
    
    def split_data(
        self,
        data: pd.DataFrame,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split data into training, validation, and test sets."""
        try:
            # Calculate split indices
            n_samples = len(data)
            train_size = int(n_samples * train_ratio)
            val_size = int(n_samples * val_ratio)
            
            # Shuffle data
            data = data.sample(frac=1, random_state=42)
            
            # Split data
            train_data = data.iloc[:train_size]
            val_data = data.iloc[train_size:train_size + val_size]
            test_data = data.iloc[train_size + val_size:]
            
            self.logger.info(
                f"Data split completed: "
                f"Train: {len(train_data)}, "
                f"Validation: {len(val_data)}, "
                f"Test: {len(test_data)}"
            )
            
            return train_data, val_data, test_data
            
        except Exception as e:
            self.logger.error(f"Error splitting data: {str(e)}")
            raise
    
    def save_processed_data(
        self,
        data: pd.DataFrame,
        file_path: str
    ) -> bool:
        """Save processed data to a file."""
        try:
            data.to_csv(file_path, index=False)
            self.logger.info(f"Processed data saved to {file_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error saving processed data: {str(e)}")
            return False
    
    def load_data(self, file_path: str) -> pd.DataFrame:
        """
        Load data from a file.
        
        Args:
            file_path: Path to the data file
            
        Returns:
            Loaded DataFrame
        """
        try:
            data = pd.read_excel(file_path)
            self.logger.info(f"Data loaded successfully from {file_path}")
            return data
            
        except Exception as e:
            self.logger.error(f"Error loading data from {file_path}: {str(e)}")
            raise
            
    def prepare_training_data(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Prepare data for training by splitting into train, validation, and test sets.
        
        Args:
            data: DataFrame containing the raw data
            
        Returns:
            Tuple of (train_data, val_data, test_data)
        """
        try:
            # Shuffle the data
            data = data.sample(frac=1, random_state=42).reset_index(drop=True)
            
            # Calculate split indices
            train_size = int(len(data) * self.config.TRAIN_SPLIT)
            val_size = int(len(data) * self.config.VAL_SPLIT)
            
            # Split the data
            train_data = data[:train_size]
            val_data = data[train_size:train_size + val_size]
            test_data = data[train_size + val_size:]
            
            self.logger.info(f"Data split into train ({len(train_data)}), "
                           f"validation ({len(val_data)}), and test ({len(test_data)}) sets")
            
            return train_data, val_data, test_data
            
        except Exception as e:
            self.logger.error(f"Error preparing training data: {str(e)}")
            raise
            
    def split_and_save_data(self, data: pd.DataFrame, prefix: str = '') -> Dict[str, str]:
        """
        Split data into train, validation, and test sets and save them.
        
        Args:
            data: DataFrame containing the raw data
            prefix: Optional prefix for the output files
            
        Returns:
            Dictionary mapping set names to their file paths
        """
        try:
            # Prepare the data
            train_data, val_data, test_data = self.prepare_training_data(data)
            
            # Generate timestamp for unique filenames
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            
            # Save the data
            file_paths = {}
            
            train_path = self.data_dir / f'{prefix}train_data_{timestamp}.xlsx'
            train_data.to_excel(train_path, index=False)
            file_paths['train'] = str(train_path)
            
            val_path = self.data_dir / f'{prefix}val_data_{timestamp}.xlsx'
            val_data.to_excel(val_path, index=False)
            file_paths['val'] = str(val_path)
            
            test_path = self.data_dir / f'{prefix}test_data_{timestamp}.xlsx'
            test_data.to_excel(test_path, index=False)
            file_paths['test'] = str(test_path)
            
            self.logger.info("Data split and saved successfully")
            return file_paths
            
        except Exception as e:
            self.logger.error(f"Error splitting and saving data: {str(e)}")
            raise
            
    def get_latest_training_data(self) -> Optional[pd.DataFrame]:
        """
        Get the latest training data file.
        
        Returns:
            Latest training data DataFrame if found, None otherwise
        """
        try:
            # Find all training data files
            training_files = list(self.data_dir.glob('training_data_episode_*.xlsx'))
            
            if not training_files:
                self.logger.warning("No training data files found")
                return None
                
            # Get the latest file
            latest_file = max(training_files, key=lambda x: x.stat().st_mtime)
            
            # Load the data
            data = self.load_data(str(latest_file))
            self.logger.info(f"Loaded latest training data from {latest_file}")
            
            return data
            
        except Exception as e:
            self.logger.error(f"Error getting latest training data: {str(e)}")
            return None 